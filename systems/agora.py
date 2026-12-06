"""Use Agora's actual OASIS engine, Zep bridge, normalizer and ReACT writer.

All differences between variants live in this isolated evaluation process. The
production defaults, databases, graph IDs and upload directories are untouched.
"""
import asyncio
import json
import os
import re
from collections import Counter
from pathlib import Path

from ..config import VARIANTS, GENERATION_MODEL
from ..gateway import complete
from ..storage import save_json
from ..prompts import output_prompt


def chapter_records(items, section):
    """Exactly one owning IEEE-1998 chapter for every canonical requirement."""
    number = int(section.split(".", 1)[0])
    owners = {"functional": 4, "data": 4, "interface": 3, "quality": 5, "constraint": 2}
    return [item for item in items if owners.get(item.get("kind"), 4) == number]


def validate_srs_render(output, items, headings):
    ids = Counter(re.findall(r"^#### \[([^\]]+)\]", output, re.M))
    expected = {item["req_id"] for item in items}
    if set(ids) != expected or any(value != 1 for value in ids.values()):
        raise ValueError(f"SRS must contain each requirement block exactly once: {dict(ids)}")
    for section, subsection in headings:
        if subsection and not re.search(r"^###\s+" + re.escape(subsection) + r"\s*$", output, re.M):
            raise ValueError(f"Missing required subsection: {subsection}")
    if re.search(r"SHALL\*\*\s+(?:Purpose and rationale:|The hardware)", output, re.I):
        raise ValueError("Malformed requirement sentence")


def render_srs(case, requirements, db_path, llm, zep=None, graph_id=None, chapter_cache=None):
    from app.services.report.identifiers import assign_srs_ids, build_rtm
    from app.services.report.react_writer import PREVIOUS_CHAPTER_CHARS, build_tools
    from app.services.report.templates.base import RenderContext, Section, agent_chapter

    items = assign_srs_ids(requirements)
    headings = json.loads(case["template_json"])
    grouped = {}
    for section, subsection in headings:
        grouped.setdefault(section, []).append(subsection)
    title_match = re.search(r"\*\*Title:\*\*\s*([^\n]+)", case.get("input_text", ""))
    title = re.sub(r"\s*[–—-]\s*Summary\s*$", "", title_match.group(1)).strip() if title_match else case["title"]
    context = RenderContext(project_name=title, domain="software", standard="ieee",
                            project=requirements.project.to_dict(), requirements=items, rtm=build_rtm(items),
                            open_items=[i.to_dict() for i in requirements.open_items], lang="en", llm=llm,
                            outline=list(grouped), tools=build_tools(items, db_path, zep, graph_id))
    parts = [f"# Software Requirements Specification: {title}"]

    def chapter_instruction(section, subsections):
        return (
            "IEEE 830-1998. {section}. Required subsections: {subsections}.\n"
            "Use ONLY each required subsection title verbatim with a ### heading in exact order (do not add extra unlisted ### headings—group requirement blocks cleanly under the supplied subsections). Keep narrative concise and non-repetitive.\n"
            "Only this chapter's assigned requirement blocks may be placed here; other requirements may be referenced by ID.\n"
            "Do not repeat full specifications in introductory or overview prose. Preserve unknown facts as TBD.\n"
            "Open status means unresolved details, not that the requirement can be silently omitted.\n"
            "Describe every supported behavior and platform. Isolate missing parameters as open decisions instead of\n"
            "replacing an entire section with TBD. Do not claim an area is inapplicable merely because it was not discussed.\n"
            "Preserve the distinction between source requirements and [Assumption] domain defaults, and do not narrow the product to an MVP.\n"
            "NEVER mention any meeting, workshop, brief, transcript, thread, or discussion role (Customer confirmation, Business Analyst, Domain Expert)."
        ).format(section=section, subsections="; ".join(subsections))

    sections = [Section(section, agent_chapter(chapter_instruction(section, subsections),
                    blocks=lambda ctx, selected=chapter_records(items, section): selected))
                for section, subsections in grouped.items()]
    for section in sections:
        body = chapter_cache[section.title] if chapter_cache is not None else section.render(context)
        context.previous.append(f"{section.title}\n{body[:PREVIOUS_CHAPTER_CHARS]}")
        parts.append("## " + section.title + "\n\n" + body)
    output = "\n\n".join(parts)
    validate_srs_render(output, items, headings)
    return output


async def free_chat(sim_id, profiles, model, rounds, brief, store):
    """OASIS scheduling/storage with unconstrained speech; no SRS action protocol or TKG."""
    import oasis
    from oasis import LLMAction
    from oasis.social_agent import AgentGraph
    from oasis.social_agent.agent import SocialAgent
    from oasis.social_agent.agent_environment import SocialEnvironment
    from oasis.social_platform.config import UserInfo
    from oasis.social_platform.typing import ActionType
    from camel.messages import BaseMessage
    from camel.prompts import TextPrompt
    from camel.toolkits import FunctionTool
    from app.services.meeting.platform import MeetingAction, MeetingPlatform
    from app.services.meeting.transcript import fetch_utterances

    class Participant(SocialAgent):
        def __init__(self, index, profile):
            super().__init__(agent_id=index, user_info=UserInfo(user_name=profile["role"], name=profile["name"],
                             description=profile.get("bio", ""), profile={"name": profile["name"], "role": profile["role"], "persona": profile.get("user_char", "")},
                             recsys_type="reddit"), user_info_template=TextPrompt("""You are {name}, the {role} in a software requirements discussion. {persona}
Speak freely using the say tool; do not invent facts."""),
                             model=model, available_actions=[ActionType.DO_NOTHING])
            self.env = SocialEnvironment(MeetingAction(index, self.channel))
            self.remove_tools(list(self.tool_dict))
            async def say(content: str) -> dict:
                """Speak freely to the other participants about the software requirements."""
                return await self.env.action.propose_requirement(content)
            self.add_tools([FunctionTool(say)])

        async def perform_action_by_llm(self):
            self.clear_memory()
            utterances = fetch_utterances(store.db_path)
            transcript = "\n".join(u.content for u in utterances)
            prompt = """Discuss the requirements freely with the other participants. Speak from your role. Use the say tool exactly once, then stop. Do not invent facts. No SRS action protocol applies.
Project input:
{brief}

Conversation:
{transcript}""".format(brief=brief, transcript=transcript)
            return await self.astep(BaseMessage.make_user_message(role_name="User", content=prompt))

    graph = AgentGraph()
    agents = [Participant(i, p) for i, p in enumerate(profiles)]
    for a in agents:
        graph.add_agent(a)
    env = oasis.make(agent_graph=graph, platform=MeetingPlatform(store.db_path))
    await env.reset()
    try:
        for n in range(rounds):
            for agent in agents:
                await env.step({agent: LLMAction()})
            store.append_event("free_chat_round", round=n + 1)
    finally:
        await env.close()


def configure_storage(work):
    """Bind all backend stores to this isolated eval attempt, even after imports."""
    from app.config import Config
    from app.models.project_model import ProjectManager
    from app.models.simulation_model import SimulationManager
    from app.models.report_model import ReportManager

    root = Path(work).resolve() / "data"
    Config.UPLOAD_FOLDER = str(root)
    Config.OASIS_SIMULATION_DATA_DIR = str(root / "simulations")
    ProjectManager.PROJECTS_DIR = str(root / "projects")
    SimulationManager.SIMULATIONS_DIR = str(root / "simulations")
    ReportManager.REPORTS_DIR = str(root / "reports")


def run_agora(case, gateway, work, system, rounds=10):
    from app.config import Config
    # app.config loads .env with override=True. Set the experiment settings AFTER that import.
    Config.LLM_BASE_URL, Config.LLM_API_KEY, Config.LLM_MODEL_NAME = gateway.url, "eval-loopback", GENERATION_MODEL
    configure_storage(work)
    from app.models.project_model import ProjectManager
    from app.models.simulation_model import SimulationManager
    from app.services.meeting.engine import MeetingRun, build_graph_services
    from app.services.meeting.run_state import RunStore
    from app.services.meeting.transcript import fetch_utterances
    from app.services.persona_generator import PersonaGenerator
    from app.services.simulation_config_generator import SimulationConfigGenerator
    from app.services.requirements.normalizer import RequirementNormalizer
    from app.services.requirements.model import RequirementSet, ProjectMeta, CanonicalItem
    from app.utils.llm_client import LLMClient

    variant = VARIANTS[system]
    evidence_ablation = None
    if variant.get("evidence_gate") is False:
        evidence_ablation = install_unverified_evidence_ablation()
        save_json(work / "evidence_ablation.json", evidence_ablation)
    project = ProjectManager.create_project(case["title"])
    project.simulation_requirement = case["input_text"]
    ProjectManager.save_extracted_text(project.project_id, case["input_text"])
    graph, zep, graph_id = {}, None, None
    llm = LLMClient()
    if variant["tkg"]:
        from app.services.ontology_generator import OntologyGenerator
        from app.services.graph_builder import GraphBuilderService
        from app.utils.zep_client import get_zep_client
        ontology = OntologyGenerator(llm).generate([case["input_text"]], case["input_text"])
        # Persist the graph ID as soon as created so a failed sample never loses its remote resource identifier.
        builder = GraphBuilderService()
        result = builder.build_graph(case["input_text"], ontology, graph_name=f"eval-{system}-{case['case_id']}",
                                     chunk_size=project.chunk_size, chunk_overlap=project.chunk_overlap,
                                     graph_id_callback=lambda gid: save_json(work / "graph_resource.json", {"graph_id": gid, "system": system}))
        graph_id, graph, zep = result.graph_id, result.graph_data, get_zep_client()
        project.graph_id, project.ontology = graph_id, ontology
        ProjectManager.save_graph(project.project_id, graph)
    ProjectManager.save_project(project)
    sim = SimulationManager.create_simulation(project.project_id, graph_id, simulation_requirement=case["input_text"])
    store = RunStore(SimulationManager.sim_dir(sim.simulation_id))
    if variant["oasis"] == "disabled":
        from app.services.meeting.graph import GraphContextRetriever
        from app.services.meeting.platform import MeetingPlatform
        context = GraphContextRetriever(graph_id, llm, zep).retrieve([], topics=[case["input_text"][:350]]) if graph_id else ""
        raw = llm.chat_json([{"role": "system", "content": """Act as a single requirements analyst. Extract atomic requirements. Return JSON {"items":[{"statement":"...","kind":"functional|quality|constraint|interface|data","actors":["..."]}]}. Label unknown facts TBD."""},
                             {"role": "user", "content": """{input_text}

Graph evidence:
{context}""".format(input_text=case["input_text"], context=context)}])
        save_json(work / "single_analyst.json", raw)
        requirements = RequirementSet(sim.simulation_id, project.project_id, model=GENERATION_MODEL, project=ProjectMeta(summary=case["input_text"]))
        for i, item in enumerate(raw["items"]):
            requirements.items.append(CanonicalItem(id=f"REQ-{i + 1}.1", thread_id=f"T-{i + 1}", status="specified",
                                                   kind=item["kind"], statement=item["statement"], actors=item.get("actors", [])))
        empty_platform = MeetingPlatform(store.db_path)
        empty_platform.db.close()
        iterations = 1
    else:
        profiles = PersonaGenerator(llm, zep, graph_id).generate(project, case["input_text"], graph)
        SimulationManager.save_profiles(sim.simulation_id, profiles)
        params = SimulationConfigGenerator(llm).generate_config(sim.simulation_id, project.project_id, graph_id,
                    case["input_text"], case["input_text"], graph.get("nodes", []), profiles)
        config = params.to_dict()
        config["round_config"].update(recommended_rounds=rounds, extra_rounds=0)
        SimulationManager.save_config(sim.simulation_id, config)
        if variant["oasis"] == "free_chat":
            from app.services.meeting.agent import create_meeting_model
            asyncio.run(free_chat(sim.simulation_id, profiles, create_meeting_model(), rounds, case["input_text"], store))
            requirements = RequirementNormalizer(llm).normalize(sim.simulation_id)
            iterations = rounds
        else:
            services = build_graph_services(sim.simulation_id, llm, variant["live_update"])
            services["normalizer"].evidence_gate = variant.get("evidence_gate", True)
            state = asyncio.run(MeetingRun(sim.simulation_id, rounds, store=store, wait_for_commands=False, **services).run())
            if state.status.value != "completed" or state.normalization_error:
                raise RuntimeError(f"Agora meeting/normalization failed: {state.error or state.normalization_error}")
            requirements = RequirementSet.from_dict(json.loads(Path(store.requirements_path).read_text(encoding="utf-8")))
            iterations = state.completed_rounds
    save_json(work / "requirements.json", requirements.to_dict())
    if evidence_ablation is not None:
        save_json(work / "evidence_ablation.json", evidence_ablation)
    if not requirements.items:
        raise RuntimeError("Agora produced no normalized requirements")
    if case["task"] == "requirements_modeling":
        transcript = "\n".join(u.content for u in fetch_utterances(store.db_path))
        output = complete(gateway, [{"role": "system", "content": output_prompt(case)},
                       {"role": "user", "content": """{input_text}

Requirements:
{requirements_json}

Meeting:
{transcript}""".format(input_text=case["input_text"], requirements_json=json.dumps(requirements.to_dict()), transcript=transcript)}])
    else:
        output = render_srs(case, requirements, store.db_path, llm, zep, graph_id)
    return output, {"iterations": iterations, "iteration_unit": "analyst_pass" if variant["oasis"] == "disabled" else "meeting_round",
                    "variant": variant, "graph_id": graph_id, "simulation_id": sim.simulation_id,
                    **({"evidence_ablation": evidence_ablation} if evidence_ablation is not None else {}),
                    "normalization_stats": requirements.stats,
                    "adapter": "Production Agora components with a shared IEEE 830-1998 evaluation outline."}


def install_unverified_evidence_ablation():
    from app.services.meeting import agent
    from app.services.meeting.srs import SrsAction
    from app.services.requirements import decisions, normalizer

    audit = {"evidence_gate": False, "action_verifications_bypassed": 0,
             "quote_verifications_bypassed": 0, "normalizer_source_gate": False,
             "grounding_prompts": "unchanged", "reference_integrity": "retained"}

    def unverified_action(evidence, observation):
        audit["action_verifications_bypassed"] += 1
        return None

    def unverified_reference(raw, utterances, *, confirmation=False):
        if not isinstance(raw, dict) or type(raw.get("rowid")) is not int:
            return None
        turn = utterances.get(raw["rowid"])
        if turn is None:
            return None
        # A confirmation still has to be a Customer review action, and an
        # explicit refusal/TBD must not become a confirmation in this ablation.
        quote = str(raw.get("quote") or "").strip()
        if confirmation and (turn.action != SrsAction.CONFIRM_SPEC.value
                             or decisions._MARKER.search(quote) or decisions._NEGATIVE.search(quote)):
            return None
        audit["quote_verifications_bypassed"] += 1
        record = {"rowid": turn.rowid, "quote": quote, "speaker": turn.speaker, "role": turn.role}
        if confirmation and "coverage" in raw:
            record["coverage"] = "full" if raw["coverage"] == "full" else "partial"
        return record

    agent.verify_evidence = unverified_action
    decisions.checked_evidence = unverified_reference
    normalizer.checked_evidence = unverified_reference
    return audit

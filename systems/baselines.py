"""Adapters invoke the checked-out frameworks, never substitute a prompt-only imitation."""
import asyncio
import json
import os
from pathlib import Path
import sys
import types

from ..config import EVAL, GENERATION_MODEL, MAX_TOKENS, TEMPERATURE
from ..gateway import complete
from ..storage import save_json
from ..prompts import output_prompt


def prompting(case, gateway, work):
    return complete(gateway, [{"role": "system", "content": output_prompt(case)}, {"role": "user", "content": case["input_text"]}], allow_truncated=case["task"] == "srs_generation"), {"iterations": 1}


def metagpt(case, gateway, work):
    sys.path.insert(0, str(EVAL / "vendor" / "metagpt"))
    import metagpt.const as metagpt_const
    import yaml
    metagpt_const.CONFIG_ROOT = work / "metagpt_config"
    metagpt_const.CONFIG_ROOT.mkdir(exist_ok=True)
    (metagpt_const.CONFIG_ROOT / "config2.yaml").write_text(yaml.safe_dump({"llm": {
        "api_type": "openai", "model": GENERATION_MODEL, "api_key": "eval-loopback", "base_url": gateway.url,
        "temperature": TEMPERATURE, "max_token": MAX_TOKENS}, "mermaid": {"engine": "none"},
        "workspace": {"path": str(work / "native")}, "exp_pool": {"enabled": False}}), encoding="utf-8")
    from metagpt.config2 import Config
    from metagpt.context import Context
    from metagpt.team import Team
    from metagpt.roles import ProductManager, Architect

    config = Config.from_llm_config({"api_type": "openai", "model": GENERATION_MODEL,
                                    "api_key": "eval-loopback", "base_url": gateway.url,
                                    "temperature": TEMPERATURE, "max_token": MAX_TOKENS})
    config.workspace.path = work / "native"
    config.mermaid.engine = "none"
    team = Team(context=Context(config=config), use_mgx=False)
    team.hire([ProductManager(config=config, use_fixed_sop=True, max_react_loop=1),
               Architect(config=config, use_fixed_sop=True, max_react_loop=1)])
    team.invest(1000)
    team.run_project("""Create the product requirements document and system design for the following software project. Produce the requirements/design artifacts; unknown details must be marked TBD.
Each native PRD/design response must finish as valid JSON within the 4096-token response budget.
Target at most 1600 output tokens per artifact: concise field values, diagrams with at most eight nodes,
short interface signatures, and no implementation code or repeated project narrative. Preserve all source
capabilities and unknowns; these limits control verbosity rather than product scope. Follow the native
action's required JSON schema and close every string/object before finishing.

{input_text}""".format(input_text=case["input_text"]))
    async def native_rounds():
        count = 0
        for _ in range(4):
            if team.env.is_idle:
                break
            await team.run(n_round=1, auto_archive=False)
            count += 1
        return team.env.history, count
    history, rounds = asyncio.run(native_rounds())
    artifacts = []
    for p in sorted((work / "native").rglob("*")):
        if p.is_file() and p.suffix in (".json", ".md"):
            artifacts.append(f"File: {p.relative_to(work)}\n{p.read_text(encoding='utf-8')}")
    if not list((work / "native").glob("*/docs/prd/*.json")) or not list((work / "native").glob("*/docs/system_design/*.json")):
        raise RuntimeError("MetaGPT must produce both native PRD and system design artifacts before SRS adaptation")
    native = "\n\n".join(artifacts)
    save_json(work / "native_result.json", {"history": str(history), "artifacts": artifacts})
    output = complete(gateway, [{"role": "system", "content": output_prompt(case)},
                               {"role": "user", "content": """Project input:
{input_text}

Native MetaGPT PRD/design:
{native}""".format(input_text=case["input_text"], native=native)}], allow_truncated=True)
    return output, {"iterations": rounds, "iteration_unit": "team_round", "adapter": "Native ProductManager + Architect fixed SOP, at most 4 team rounds and 1 action per role/round; verified PRD and system design plus one SRS conversion call (included in telemetry)."}


def iredev(case, gateway, work):
    vendor = EVAL / "vendor" / "iReDev"
    os.chdir(vendor)
    # This vendor calls its Python package 'backend'; remove Agora's parent to avoid a collision.
    sys.path.insert(0, str(vendor))
    from backend.iReqDev import iReqDevTeam
    import yaml

    config_path = work / "llm_config.yaml"
    config_path.write_text(yaml.safe_dump({"llm": {"type": "openai", "api_key": "eval-loopback", "base_url": gateway.url,
                                                 "model": GENERATION_MODEL, "temperature": TEMPERATURE, "max_output_tokens": MAX_TOKENS},
                                           "rate_limits": {}}), encoding="utf-8")
    (work / "native").mkdir(exist_ok=True)
    team = iReqDevTeam(project_name="benchmark", output_dir=str(work / "native"), config_path=str(config_path),
                       human_in_loop=False, max_review_rounds=3, language="en")
    # Keep the native chapter writer/reviewer, supplying the approved heading hierarchy when provided.
    headings = json.loads(case["template_json"] or "[]")
    if headings:
        grouped = {}
        for section, subsection in headings:
            grouped.setdefault(section, []).append(subsection)
        template_path = work / "ieee_1998_template.txt"
        template_path.write_text("\n\n".join("# " + section + "\n" + "\n".join("## " + sub for sub in subs) for section, subs in grouped.items()), encoding="utf-8")
        team.archivist_agent.srs_template_path = str(template_path)
    customer = team.customer
    customer._human_input_only = lambda **_: case["input_text"]
    def choose(_question, candidates):
        if not candidates or not candidates.get("candidate_1"):
            raise RuntimeError("iReDev customer candidate generation failed; no human-input fallback in benchmark")
        return str(candidates["candidate_1"])
    customer._present_and_select = choose
    team.run()
    outputs = list((work / "native").rglob("SRS.md"))
    if len(outputs) != 1:
        raise RuntimeError("iReDev did not produce exactly one SRS.md")
    issues = list((work / "native").rglob("issue_*.md"))
    if not issues or (len(issues) < 3 and not any("**APPROVED**" in p.read_text(encoding="utf-8") for p in issues)):
        raise RuntimeError("iReDev returned before its review loop reached approval or the configured 3-round cap")
    srs_text = outputs[0].read_text(encoding="utf-8")
    if case["task"] == "requirements_modeling":
        output = complete(gateway, [{"role": "system", "content": output_prompt(case)},
                                    {"role": "user", "content": """Project input:
{input_text}

Native iReDev SRS:
{native}""".format(input_text=case["input_text"], native=srs_text)}], allow_truncated=True)
        return output, {"iterations": len(issues), "iteration_unit": "review_round",
                "adapter": "Native nine-stage workflow; initial input supplied automatically; customer selects first LLM-generated candidate; up to 3 native reviews; plus one actor/use-case extraction call."}
    return srs_text, {"iterations": len(issues), "iteration_unit": "review_round",
            "adapter": "Native nine-stage workflow; initial input supplied automatically; customer selects first LLM-generated candidate; up to 3 native reviews."}


def agent4re(case, gateway, work):
    vendor = EVAL / "vendor" / "agent4re"
    sys.path.insert(0, str(vendor))
    os.environ.update(OPENAI_API_KEY="eval-loopback", OPENAI_API_BASE=gateway.url, OPENAI_BASE_URL=gateway.url,
                      AGENT4RE_MODEL="openai/" + GENERATION_MODEL)
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.adk.models.lite_llm import LiteLlm
    from google.genai import types as genai_types
    from requirements_engineering_agent.agent import root_agent

    def configure(agent):
        if hasattr(agent, "model"):
            agent.model = LiteLlm(model="openai/" + GENERATION_MODEL, api_base=gateway.url, api_key="eval-loopback")
            agent.generate_content_config = genai_types.GenerateContentConfig(temperature=TEMPERATURE, max_output_tokens=MAX_TOKENS)
        for child in agent.sub_agents:
            configure(child)
    configure(root_agent)

    async def run():
        service = InMemorySessionService()
        await service.create_session(app_name="benchmark", user_id="eval", session_id="sample")
        runner = Runner(agent=root_agent, app_name="benchmark", session_service=service)
        events = []
        message = genai_types.Content(role="user", parts=[genai_types.Part(text="""{input_text}

{output_prompt}""".format(input_text=case["input_text"], output_prompt=output_prompt(case)))])
        async for event in runner.run_async(user_id="eval", session_id="sample", new_message=message):
            events.append(event.model_dump(mode="json"))
        session = await service.get_session(app_name="benchmark", user_id="eval", session_id="sample")
        save_json(work / "native_events.json", events)
        save_json(work / "native_state.json", session.state)
        output = session.state.get("generated_requirements")
        if not output:
            raise RuntimeError("AGENT4RE never reached its native SRS generation stage")
        return output, {"iterations": sum(e.get("author") == "InterviewAgent" for e in events), "iteration_unit": "interviewer_event",
                        "adapter": "Native ADK orchestrator and elicitation loop, max 10 rounds; no fabricated user refinement feedback."}
    return asyncio.run(run())


ADAPTERS = {"prompting": prompting, "metagpt": metagpt, "iredev": iredev, "agent4re": agent4re}

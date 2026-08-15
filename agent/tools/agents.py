"""
The run_agent tool: delegate a task to a sub agent, which runs as an agent-kind background job
through the same registry as background commands.
"""
from pydantic_ai import RunContext
from pydantic_ai.exceptions import ModelRetry

import subagents

from ..deps import AgentDeps
from .shell import _background_notice


async def run_agent(
    ctx: RunContext[AgentDeps],
    description: str,
    prompt: str,
    agent_type: str = "general",
) -> str:
    """
    Delegate a task to a sub agent, which works in a fresh isolated context and hands only its
    final report back to you.

    Sub agents always run in the background: this call returns a job id immediately, and you
    will get a <task-notification> when it finishes, with the final report in the
    notification's <result> field — do not poll for it. The sub agent knows nothing about the
    current conversation, so write the prompt the way you would brief a new colleague: the
    goal, the necessary background, and what the report needs to cover. The user cannot see its
    report, so you need to relay the key points. The available agent types are listed in the
    system prompt.

    Args:
        description: a short summary of the task (3-5 words), shown in the job list
        prompt: the full task description for the sub agent
        agent_type: which agent type to use
    """
    atype = subagents.get_agent_type(agent_type)
    if atype is None:
        available = ", ".join(t.name for t in subagents.list_agent_types())
        raise ModelRetry(f"agent type {agent_type} does not exist; available types: {available}")

    registry = ctx.deps.job_registry
    job = await registry.spawn_agent(
        description,
        lambda job: subagents.run_subagent(atype, prompt, job, ctx.deps),
    )
    return _background_notice(job, f"The sub agent started working in the background, job id: {job.id}; the completion notification will carry its final report in the <result> field")

"""Thin factory that returns a stock OpenAI Agents SDK ``Agent`` wired to Ziwei."""

from __future__ import annotations

from typing import Any

from agents import Agent

from .model import (
    IZTRO_HYBRID_MODEL,
    IZTRO_BAZI_FAST_MODEL,
    IZTRO_QIMEN_FAST_MODEL,
    IZTRO_BAZI_MODEL,
    IZTRO_QIMEN_MODEL,
    IZTRO_ZIWEI_FAST_MODEL,
    IZTRO_ZIWEI_MODEL,
    iztro_hybrid_model,
    iztro_bazi_fast_model,
    iztro_qimen_fast_model,
    iztro_bazi_model,
    iztro_qimen_model,
    iztro_ziwei_fast_model,
    iztro_ziwei_model,
)


def iztro_ziwei_agent(
    *,
    name: str = "Ziwei",
    instructions: str | None = None,
    tools: list[Any] | None = None,
    mcp_servers: list[Any] | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    model_name: str = IZTRO_ZIWEI_MODEL,
    **agent_kwargs: Any,
) -> Agent:
    """Return a stock ``agents.Agent`` whose model is the hosted Ziwei agent.

    Use it with the normal SDK: ``Runner.run(agent, "…", session=ChatSession(...))``.
    Developer ``tools`` (define with ``@function_tool``) and ``mcp_servers``
    (``agents.mcp``) run locally; the iztro chart tools stay hidden on the server.
    Human-in-the-loop and tool-call modes are native SDK features (``needs_approval``,
    ``ModelSettings.tool_choice``).

        from iztro_agents import iztro_ziwei_agent, ChatSession, function_tool
        from agents import Runner

        @function_tool
        def add_to_calendar(date: str, title: str) -> str: ...

        agent = iztro_ziwei_agent(tools=[add_to_calendar], api_key=KEY)
        session = ChatSession(external_user_id="user_42")
        result = await Runner.run(agent, "…", session=session)

    Which server-side tools ran is on ``result.raw_responses[i].tool_event`` /
    ``.iztro_tools`` (non-streaming) or surfaces as :class:`IztroToolEvent`
    (streaming).
    """
    return Agent(
        name=name,
        instructions=instructions,
        model=iztro_ziwei_model(api_key=api_key, base_url=base_url, model=model_name),
        tools=list(tools or []),
        mcp_servers=list(mcp_servers or []),
        **agent_kwargs,
    )


def iztro_bazi_agent(
    *,
    name: str = "Bazi",
    instructions: str | None = None,
    tools: list[Any] | None = None,
    mcp_servers: list[Any] | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    model_name: str = IZTRO_BAZI_MODEL,
    **agent_kwargs: Any,
) -> Agent:
    """Build the Four Pillars agent."""
    return Agent(
        name=name,
        instructions=instructions,
        model=iztro_bazi_model(api_key=api_key, base_url=base_url, model=model_name),
        tools=list(tools or []),
        mcp_servers=list(mcp_servers or []),
        **agent_kwargs,
    )


def iztro_qimen_agent(
    *,
    name: str = "Qimen",
    instructions: str | None = None,
    tools: list[Any] | None = None,
    mcp_servers: list[Any] | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    model_name: str = IZTRO_QIMEN_MODEL,
    **agent_kwargs: Any,
) -> Agent:
    """Return a stock ``agents.Agent`` whose model is the hosted Qimen agent.

    The Qimen model handles one concrete matter from the question time and needs no
    birth details. Pin a user's local question time with
    ``ModelSettings(metadata={"current_datetime": ...})``.

    Public calculation names returned by the API are available through ``tool_event`` /
    ``iztro_tools`` and :class:`IztroToolEvent`, the same way as
    ``iztro_ziwei_agent``. Developer ``tools`` and ``mcp_servers`` use the standard
    OpenAI Agents SDK interfaces.
    """
    return Agent(
        name=name,
        instructions=instructions,
        model=iztro_qimen_model(api_key=api_key, base_url=base_url, model=model_name),
        tools=list(tools or []),
        mcp_servers=list(mcp_servers or []),
        **agent_kwargs,
    )


def iztro_ziwei_fast_agent(
    *,
    name: str = "Ziwei Fast",
    instructions: str | None = None,
    tools: list[Any] | None = None,
    mcp_servers: list[Any] | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    model_name: str = IZTRO_ZIWEI_FAST_MODEL,
    **agent_kwargs: Any,
) -> Agent:
    """Return a stock Agent backed by the faster, lower-token, lower-cost Ziwei model."""
    return Agent(
        name=name,
        instructions=instructions,
        model=iztro_ziwei_fast_model(api_key=api_key, base_url=base_url, model=model_name),
        tools=list(tools or []),
        mcp_servers=list(mcp_servers or []),
        **agent_kwargs,
    )


def iztro_bazi_fast_agent(
    *,
    name: str = "Bazi Fast",
    instructions: str | None = None,
    tools: list[Any] | None = None,
    mcp_servers: list[Any] | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    model_name: str = IZTRO_BAZI_FAST_MODEL,
    **agent_kwargs: Any,
) -> Agent:
    """Build the fast Four Pillars agent."""
    return Agent(
        name=name,
        instructions=instructions,
        model=iztro_bazi_fast_model(api_key=api_key, base_url=base_url, model=model_name),
        tools=list(tools or []),
        mcp_servers=list(mcp_servers or []),
        **agent_kwargs,
    )


def iztro_qimen_fast_agent(
    *,
    name: str = "Qimen Fast",
    instructions: str | None = None,
    tools: list[Any] | None = None,
    mcp_servers: list[Any] | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    model_name: str = IZTRO_QIMEN_FAST_MODEL,
    **agent_kwargs: Any,
) -> Agent:
    """Return a stock Agent backed by the faster, lower-token, lower-cost Qimen model."""
    return Agent(
        name=name,
        instructions=instructions,
        model=iztro_qimen_fast_model(api_key=api_key, base_url=base_url, model=model_name),
        tools=list(tools or []),
        mcp_servers=list(mcp_servers or []),
        **agent_kwargs,
    )


def iztro_hybrid_agent(
    *,
    name: str = "Ziwei + Qimen",
    instructions: str | None = None,
    tools: list[Any] | None = None,
    mcp_servers: list[Any] | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    model_name: str = IZTRO_HYBRID_MODEL,
    **agent_kwargs: Any,
) -> Agent:
    """Return a stock ``agents.Agent`` backed by the callable hybrid model."""
    return Agent(
        name=name,
        instructions=instructions,
        model=iztro_hybrid_model(api_key=api_key, base_url=base_url, model=model_name),
        tools=list(tools or []),
        mcp_servers=list(mcp_servers or []),
        **agent_kwargs,
    )

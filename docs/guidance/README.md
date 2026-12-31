# Repository learning guide

This guide explains how to explore this codebase in a deliberate order, where behavior lives, how its layers connect, and how to adapt the template for a different product. It is an orientation map, not a substitute for reading the implementation and its tests.

## Start here

1. Read the project [README](../../README.md) for intent, local setup, commands, and broad capabilities.
2. Read [Repository map](repository-map.md) to understand folders and modules, then follow a feature end to end using [Feature traces](feature-traces.md).
3. Use [Project-type guidance](project-types.md) and its runnable examples when choosing simple GenAI, RAG, agent, or multi-agent patterns.
4. Use [Starting a project from this template](starting-a-project.md) when adapting it to another product.
5. Follow the [production checklist](production.md) for provider setup, worker contracts and release verification.
6. Check the code and tests whenever guidance and implementation seem inconsistent; executable behavior wins.

## Three complementary ways to explore

- **Outside in:** begin at an entry point (HTTP route, CLI command, or worker), follow it into application services, then ports, adapter implementations, and storage/configuration.
- **Inside out:** begin with domain models and ports, then discover which use cases consume them and which adapters implement them.
- **Behavior first:** locate a focused test, understand its fixture, then inspect the implementation and add a test before changing behavior.

Prefer a vertical slice over reading every source file sequentially. Start with one use case (chat, RAG, or ingestion) and follow its calls and tests before exploring optional capabilities.

## Repository facts to keep in mind

- This is a Python 3.12+ package using a ports-and-adapters / hexagonal design.
- `src/genai_platform/domain` contains product concepts, policies, and ports; `application` implements workflows against those ports; `adapters` connects external interfaces and infrastructure; `bootstrap` composes the running system.
- `tests/unit/test_architecture.py` checks the inward dependency rules. Keep it passing when adding modules.
- `configs/environments/local.yaml` configures a simple local setup, but local behavior is not entirely in-memory: the eval store defaults to SQLite. The core model tiers use the deterministic `fake` provider.
- `.env.example` is an environment-variable reference/template. The settings loader does not automatically read a `.env` file. Export variables in the process environment or inject them through your runtime.
- The checked-in staging/production configuration and deploy manifests contain example identity, domain, and image values. Review and replace them before deployment.
- The root README currently has a license placeholder; choose and add an actual license before distributing a derived project.

## Guide contents

- [Repository map](repository-map.md): root files, layer boundaries, source modules, test families, configuration, deployment, and documentation.
- [Feature traces](feature-traces.md): concrete call paths for API startup, chat, RAG, ingestion, workers, persistence, evals, and deployment.
- [Project-type guidance](project-types.md): building simple GenAI, RAG, single-agent, and multi-agent applications with tunable options and file traces.
- [Starting a project from this template](starting-a-project.md): decisions, files to customize, implementation sequence, testing, and what to retain or remove.
- [Runnable examples](../../examples/README.md): working project starters under the `examples/` folder.

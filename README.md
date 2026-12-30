# SlateKB Hub

Companion source code, benchmarks, and reproducible examples for public workspaces and technical articles on [hub.slatekb.com](https://hub.slatekb.com/).

## Repository Layout

Code is organized by workspace and article/topic subfolder:

```text
<workspace>/<post-or-topic>/
```

For example:

- `linux/<post-slug>/` — companion code and benchmarks for [hub.slatekb.com/linux](https://hub.slatekb.com/linux)

Each subfolder is self-contained with its own build/run instructions and README.

## Public MCP Access

Connect any MCP-compatible coding agent directly to a public Hub workspace in read-only mode (no API key required):

```sh
claude mcp add --transport http linux https://hub.slatekb.com/linux/mcp
```

## License

MIT — see [LICENSE](LICENSE).

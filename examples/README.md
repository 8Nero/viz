# Examples

[The docs](../docs/examples.md) show a picture of each script, what it is about and things to try. After [setup](../docs/start.md), run one from the repository root.

```sh
uv run examples/basics/quickstart.py
```

- **[basics](../docs/basics.md)** has scripts that each show one part of viz with data of their own.
- **[recordings](../docs/use-cases.md)** has scripts that each ask a question of a published recording. [download.py](recordings/download.py) gets it once, checks it against [sources.json](recordings/sources.json) and keeps it in [data](data), where Git ignores it. Each script credits its data and the tutorial or paper it follows.

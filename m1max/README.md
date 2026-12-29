# m1max: antirez's agent, server and command line on an engine for DeepSeek V4.1 Flash 1214, for an M1 Max with 64 GB

`make deepseek-setup` in the directory above builds it and fetches its model pack; the page above says how to use it. It is made for one model, one pack and one machine and reads no other file.

| File | What it is |
| --- | --- |
| `engine.m` | the engine: files, memory, the pass through the model, the draft model, the draw, the rules against loops, conversations and their files, pictures |
| `kernels.metal` | its kernels |
| `one_thread.c`, `one_thread.h` | the threads of antirez's programs as tasks on one thread |
| `ds4_agent.c`, `ds4_server.c`, `ds4_cli.c`, `ds4_help.c`, `ds4_web.c`, `ds4_kvstore.c`, `linenoise.c` and their headers | antirez/ds4 as of `f2593ef8`, with `/defused` (`/e5b`), `/blackfrost`, `/vision`, `--batch`, `--trash`, `--tool-advice`, `--skip-negligible` and `--keep-experts` added |
| `ds4_batch.h`, `hands.c` with `names.py`, `sheet.py`, `look.js`, `says.sh` | `--batch on`: the script a step, and the commands it knows beside the shell (`read`, `search`, `edit`, `insert`, `replace`, `write`, `undo`, `finish`) |
| `trash_rm.c` | the `rm` the model's commands find: it moves files to the Trash |
| `licenses/` | whose work is in here: Apache 2.0, and `BLACKFROST.txt` for the factors of `/blackfrost` |
| `setup.py`, `MANIFEST` | the files of the pack and the image encoder, their sizes and SHA-256 |

**Exit codes.** 75: the engine already runs in another window. 77: too little memory to start. 76: it ended itself because the Mac was running out of memory.

**Memory.** Experts take what other programs leave, at most 3,584 of them (31.9 GB); under pressure they are given back, down to 1,139 (10.2 GB). Two seconds after its last work the engine lends their memory to macOS; with `--keep-experts on` it does not. The measurements were made with a higher limit for what the graphics part may hold; it lasts until the next restart, and without it the engine takes fewer experts:

```sh
sudo sysctl -w iogpu.wired_limit_mb=59808 vm.global_user_wire_limit=58497454571 vm.user_wire_limit=58497454571
```

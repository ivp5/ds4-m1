"""switch_unread.py -- the switches a queue job SETS that no engine or harness reads (from this repository's queue/admission.py, 12-10).
A SWITCH is a name matching SWITCH. The job SETS a switch when its text holds it as a dict key ("NAME": ...), as NAME=... in a shell line, or as the target of
os.environ["NAME"] = ..., setenv("NAME" or putenv("NAME". The job READS a switch itself when it calls os.environ.get("NAME") or getenv("NAME"), or uses
os.environ["NAME"] as a value -- an assignment to os.environ["NAME"] is a set, not a read; a comparison (==) is a read. unread(text, readers) returns the sorted list
of the switches the job sets that are neither in readers (the names some engine or harness reads) nor read by the job itself."""
import re
SWITCH = r"(?:HY4S|HY4V|HY4|NEON|GGML)_[A-Z0-9_]*[A-Z0-9]"
SET = re.compile(r"""["'](%s)["']\s*:|\b(%s)=|(?:environ\[|setenv\(|putenv\()["'](%s)""" % (SWITCH, SWITCH, SWITCH))
READ = re.compile(r"""(?:environ\.get\(|getenv\(|environ\[)\s*["'](%s)["']""" % SWITCH)
ASSIGN = re.compile(r"""environ\[["'](%s)["']\]\s*=(?!=)""" % SWITCH)
def unread(text, readers):
    set_by_job = sorted({next(g for g in m.groups() if g) for m in SET.finditer(text)})
    read_by_job = set()
    for m in READ.finditer(text):
        name = m.group(1)
        tail = text[m.end():]
        if m.group(0).endswith("["):
            if re.match(r"\s*=(?!=)", tail):
                continue
        read_by_job.add(name)
    return [name for name in set_by_job if name not in readers and name not in read_by_job]

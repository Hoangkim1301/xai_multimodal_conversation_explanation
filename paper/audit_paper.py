"""Structural + citation audit for paper.tex (Phase 5a)."""
import re
import sys

src = open("paper/paper.tex", encoding="utf-8").read()
problems = []

# 1) citation keys vs bib entries (supports both \bibitem and references.bib)
cites = set()
for m in re.finditer(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}", src):
    for k in m.group(1).split(","):
        if k.strip():
            cites.add(k.strip())
bibs = set(re.findall(r"\\bibitem\{([^}]*)\}", src))
for m in re.finditer(r"\\bibliography\{([^}]*)\}", src):
    for bname in m.group(1).split(","):
        bpath = "paper/%s.bib" % bname.strip()
        try:
            bsrc = open(bpath, encoding="utf-8").read()
            bibs.update(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bsrc))
        except FileNotFoundError:
            problems.append("missing bibliography file: %s" % bpath)
missing = sorted(cites - bibs)
orphans = sorted(bibs - cites)
if missing:
    problems.append("cite keys with no bib entry: %s" % missing)
if orphans:
    problems.append("bib entry never cited: %s" % orphans)
print("cites=%d bib_entries=%d" % (len(cites), len(bibs)))

# 2) environment balance
env_stack = []
ok = True
for m in re.finditer(r"\\(begin|end)\{([a-zA-Z*]+)\}", src):
    tag, env = m.group(1), m.group(2)
    if tag == "begin":
        env_stack.append(env)
    else:
        if not env_stack or env_stack[-1] != env:
            problems.append("environment mismatch at '%s' (stack tail: %s)" % (env, env_stack[-3:]))
            ok = False
            break
        env_stack.pop()
if ok and env_stack:
    problems.append("unclosed environments: %s" % env_stack)

# 3) brace balance (comments stripped)
def strip_comments(s):
    out = []
    for line in s.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("%"):
            continue
        out.append(line.split("%", 1)[0])
    return "\n".join(out)

body = strip_comments(src)
depth = 0
for i, ch in enumerate(body):
    if ch == "{":
        depth += 1
    elif ch == "}":
        depth -= 1
        if depth < 0:
            problems.append("unbalanced brace at char %d" % i)
            break
if depth != 0:
    problems.append("brace depth at EOF: %d" % depth)

# 4) raw & / # outside tabularx
lines = body.splitlines()
in_tab = 0
for n, l in enumerate(lines, 1):
    in_tab += l.count("\\begin{tabularx}") - l.count("\\end{tabularx}")
    if in_tab > 0:
        continue
    if l.lstrip().startswith("%"):
        continue
    if re.search(r"&(?![\\&])", l):
        problems.append("raw '&' line %d: %s" % (n, l.strip()[:80]))
    if re.search(r"(?<!\\)#", l):
        problems.append("raw '#' line %d: %s" % (n, l.strip()[:80]))

# 5) labels vs refs
labels = set(re.findall(r"\\label\{([^}]*)\}", src))
refs = set(re.findall(r"\\(?:ref|eqref)\{([^}]*)\}", src))
badrefs = sorted(refs - labels)
if badrefs:
    problems.append("ref without label: %s" % badrefs)
unused = sorted(labels - refs)
if unused:
    print("note: labels never referenced: %s" % unused)
print("labels=%d refs=%d" % (len(labels), len(refs)))

# 6) rough word count of prose (strip preamble and thebibliography)
core = src.split("\\begin{document}", 1)[1]
core = re.split(r"\\(?:begin\{thebibliography\}|bibliography\{)", core, maxsplit=1)[0]
words = re.sub(r"[{}%&~_^\\]", " ", re.sub(r"\\[a-zA-Z]+\{?[^{}]*\}?", " ", core))
print("prose word count (doc body, excl. refs): ~%d" % len(words.split()))

print("\nPROBLEMS:" if problems else "\nALL CHECKS PASSED")
for p in problems:
    print(" -", p)
sys.exit(1 if problems else 0)

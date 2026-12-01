r"""Write the cross-document reference maps between the paper and its supplementary material.

Reads main.aux and supplementary.aux (from a previous compile, path given as argument) and writes
journal_csl/tables/supp_refs.tex (\sref in the paper) and journal_csl/tables/main_refs.tex (\mref in the supplement).
"""
import re
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "journal_csl" / "tables"
build = Path(sys.argv[1])


def labels(aux):
    return dict(re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", (build / aux).read_text(errors="ignore")))


for aux, out, pre in (("supplementary.aux", "supp_refs.tex", "sr"), ("main.aux", "main_refs.tex", "mr")):
    L = labels(aux)
    (OUT / out).write_text("".join(f"\\expandafter\\def\\csname {pre}@{k}\\endcsname{{{v}}}\n"
                                   for k, v in sorted(L.items()) if k[:4] in ("tab:", "sec:", "app:", "sup:", "fig:")))
    print(out, len(L))

"""Standalone local HTML inspection report; it never marks cases as reviewed."""

from html import escape
from pathlib import Path

from model_regression.dataset import EmailDataset, dataset_summary
from model_regression.errors import DatasetError


def render_dataset_report(dataset: EmailDataset) -> str:
    stats = dataset_summary(dataset)
    cards = []
    for case in dataset.cases:
        category = case.expected_output.category
        cards.append(
            f'<details class="case" data-category="{escape(category)}" '
            f'data-difficulty="{escape(case.expected_difficulty)}" '
            f'data-language="{escape(case.language)}" '
            f'data-status="{escape(case.human_review.status)}">'
            f"<summary>{escape(case.id)} · {escape(category)} · "
            f"{escape(case.expected_difficulty)} · {escape(case.language)} · "
            f"{escape(case.human_review.status)}</summary>"
            f"<h3>E-Mail</h3><pre>{escape(case.input)}</pre>"
            f"<h3>Referenzzusammenfassung</h3><p>{escape(case.expected_output.summary)}</p>"
            f"<h3>Warum dieser Fall?</h3><p>{escape(case.notes)}</p>"
            f'<p class="tags">Tags: {escape(", ".join(case.tags))}</p></details>'
        )
    counts = " · ".join(f"{escape(k)}: {v}" for k, v in stats["categories"].items())
    reviewed = stats["human_review"].get("approved", 0)
    return (
        '<!doctype html><html lang="de"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Support-E-Mails – Datensatzprüfung</title><style>"
        "body{font:16px/1.6 system-ui,sans-serif;background:#f2f5f8;color:#182638;"
        "max-width:1080px;margin:32px auto;padding:0 20px}h1{line-height:1.2}"
        ".notice{background:#fff0cd;padding:16px;border-left:5px solid #a56a00}"
        ".filters{display:flex;flex-wrap:wrap;gap:12px;margin:24px 0}"
        "select,input{font:inherit;padding:8px;max-width:100%}label{display:grid;gap:4px}"
        ".case{background:white;border:1px solid #d5dfe8;border-radius:8px;"
        "padding:14px 20px;margin:12px 0}summary{cursor:pointer;font-weight:650}"
        "pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit;background:#f5f7fa;"
        "padding:14px}h3{font-size:15px;margin-bottom:4px}.tags{color:#4b6176}"
        "code{overflow-wrap:anywhere}[hidden]{display:none!important}"
        "</style></head><body><h1>Support-E-Mail-Datensatz</h1>"
        f"<p>Version {escape(dataset.version)} · {stats['total_cases']} Fälle · {counts}</p>"
        '<p class="notice"><strong>KI-generierte synthetische Testdaten.</strong> '
        f"Menschlich freigegeben: {reviewed}/{stats['total_cases']}. "
        "Diese Ansicht dient zum Lesen und Filtern; sie speichert keine Freigaben. "
        "Labels, Zusammenfassungen und Schwierigkeit müssen vor einer menschlichen "
        "Freigabe geprüft werden.</p>"
        '<div class="filters"><label>Kategorie<select id="category">'
        '<option value="">Alle</option><option>billing</option><option>technical</option>'
        "<option>account</option><option>general</option></select></label>"
        '<label>Schwierigkeit<select id="difficulty"><option value="">Alle</option>'
        "<option>easy</option><option>medium</option><option>hard</option></select></label>"
        '<label>Sprache<select id="language"><option value="">Alle</option>'
        "<option>de</option><option>en</option><option>mixed</option></select></label>"
        '<label>Review<select id="status"><option value="">Alle</option>'
        "<option>pending</option><option>approved</option><option>rejected</option>"
        '</select></label><label>Suche<input id="query" type="search"></label></div>'
        '<p id="visible" aria-live="polite"></p>'
        + "".join(cards)
        + f"<footer><p>Datensatz-SHA-256: <code>{stats['sha256']}</code></p></footer>"
        '<script>const cards=[...document.querySelectorAll(".case")];'
        "function filter(){let count=0;"
        'const q=document.getElementById("query").value.toLowerCase();'
        'for(const card of cards){const ok=["category","difficulty","language","status"].every('
        "key=>!document.getElementById(key).value||card.dataset[key]==="
        "document.getElementById(key).value)&&card.textContent.toLowerCase().includes(q);"
        "card.hidden=!ok;if(ok)count++;}"
        'document.getElementById("visible").textContent=count+" Fälle angezeigt";}'
        'document.querySelectorAll("select,input").forEach(el=>el.addEventListener("input",filter));'
        "filter();</script></body></html>"
    )


def write_dataset_report(dataset: EmailDataset, path: str | Path) -> Path:
    output = Path(path)
    if output.suffix.lower() not in {".html", ".htm"}:
        raise DatasetError("The report output must be an .html or .htm file.")
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(render_dataset_report(dataset), encoding="utf-8")
    except OSError as exc:
        raise DatasetError("Cannot write the dataset report; check the output path.") from exc
    return output

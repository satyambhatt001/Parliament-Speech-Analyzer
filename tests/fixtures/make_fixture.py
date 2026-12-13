"""Builds sample_search.json: a trimmed copy of a real Sansad API search response
(two items, metadata values copied verbatim, member/keyword lists shortened)."""
import json
from pathlib import Path


def v(x, lang=""):
    return {"value": x, "language": lang, "authority": None, "confidence": -1, "place": 0}


def vals(xs):
    return [dict(v(x), place=i) for i, x in enumerate(xs)]


def item(uuid, handle, title, members, issued, ls, sess, debate_type, keywords, lang=None):
    md = {
        "dc.contributor.members": vals(members),
        "dc.date.issued": [v(issued)],
        "dc.identifier.loksabhanumber": [v(ls)],
        "dc.identifier.sessionnumber": [v(sess)],
        "dc.identifier.uri": [v(f"https://elibrary.sansad.in/handle/{handle}")],
        "dc.title": [v(title)],
        "dc.type": [v("Part 2(Other than Questions And Answers)")],
        "dc.type.debate": [v(debate_type)],
    }
    if keywords:
        md["dc.identifier.keyword"] = vals(keywords)
    if lang:
        md["dc.language.iso"] = [v(lang)]
    return {"_embedded": {"indexableObject": {
        "id": uuid, "uuid": uuid, "name": title, "handle": handle, "metadata": md,
        "lastModified": "2025-04-01T12:11:55.851+00:00", "type": "item"}}}


data = {"_embedded": {"searchResult": {
    "_embedded": {"objects": [
        item("28988d5c-a841-465c-8801-c31b71b617b5", "123456789/397805",
             "General discussion on the Union  Budget 2020-21 (Discussion not concluded).",
             ["A. Ganeshamurthi", "A. M. Ariff", "Supriya Sule", "Hema Malini", "P.P. Chaudhary",
              "T. Sumathy (A) Thamizhachi Thangapandian"],
             "2020-02-10", "17", "III", "BUDGET (GENERAL)",
             ["Agriculture", "Fiscal Deficit", "Goods and Services Tax (GST)", "Minimum Support  Prices (MSP)"],
             lang="Original"),
        item("334951c6-0e63-4493-88f2-43e72bb4ce6d", "123456789/430229",
             "Discussion regarding Bhopal Gas Tragedy.",
             ["Basudeb Acharia", "P. Chidambaram", "Sushma Swaraj", "Mulayam Singh Yadav"],
             "2010-08-11", "15", "V", "SHORT DURATION DISCUSSIONS (RULE-193)",
             ["Bhopal Gas Tragedy", "Union Carbide", "Victims"]),
    ]},
    "page": {"number": 0, "size": 2, "totalPages": 1, "totalElements": 2},
}}}

Path(__file__).with_name("sample_search.json").write_text(json.dumps(data, indent=1))

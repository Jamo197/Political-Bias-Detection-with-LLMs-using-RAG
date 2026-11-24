"""Tests for extraction/bundestag_api.py.

* offline: parse a tiny hand-written protocol XML into speeches
* network (``pytest -m network``): fetch real metadata and one real speech from the DIP API
  (needs BUNDESTAG_DIP_API_KEY in .env.local)
"""

import importlib.util
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("bundestag_api", ROOT / "extraction" / "bundestag_api.py")
api = importlib.util.module_from_spec(spec)
spec.loader.exec_module(api)

XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<dbtplenarprotokoll>
 <sitzungsverlauf>
  <tagesordnungspunkt top-id="Tagesordnungspunkt 1">
   <rede id="ID2100100">
    <p klasse="redner"><redner id="1"><name><vorname>Erika</vorname><nachname>Muster</nachname>
      <fraktion>SPD</fraktion></name></redner></p>
    <p klasse="J_1">Sehr geehrte Damen und Herren,</p>
    <kommentar>(Beifall bei der SPD)</kommentar>
    <p klasse="J">wir   haben   viel vor.</p>
   </rede>
  </tagesordnungspunkt>
 </sitzungsverlauf>
</dbtplenarprotokoll>"""


def test_parse_speeches_offline():
    speeches = api.parse_speeches(XML, "2025-03-25", "21/1", 21)
    assert len(speeches) == 1
    meta = speeches[0]["metadata"]
    assert meta["speech_id"] == "ID2100100"
    assert meta["party"] == "SPD"
    assert meta["year"] == 2025
    assert meta["legislative_period"] == 21
    text = speeches[0]["text"]
    assert "[(Beifall bei der SPD)]" in text  # interjection kept inline in brackets
    assert "  " not in text  # whitespace normalised


def test_parse_invalid_xml_returns_empty():
    assert api.parse_speeches(b"<not xml", "2025-01-01", "21/1", 21) == []


needs_key = pytest.mark.skipif(not os.getenv("BUNDESTAG_DIP_API_KEY"), reason="no DIP API key")


@pytest.mark.network
@needs_key
def test_fetch_one_protocol_and_speech():
    protocols = api.get_protocols_for_period("2025-03-25", "2025-03-25")
    assert protocols, "DIP returned no protocol for 2025-03-25"
    fundstelle = protocols[0].get("fundstelle", {})
    xml_url = fundstelle.get("xml_url") or fundstelle.get("pdf_url", "").replace(".pdf", ".xml")
    speeches = api.extract_speeches_from_xml(
        xml_url, protocols[0]["datum"], protocols[0]["id"], protocols[0]["wahlperiode"]
    )
    assert speeches and speeches[0]["text"]
    assert speeches[0]["metadata"]["source"] == "Bundestag DIP"


def test_clean_interjections_placeholders():
    spec2 = importlib.util.spec_from_file_location("ci", ROOT / "extraction" / "clean_interjections.py")
    ci = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(ci)
    text, ints = ci.clean_speech("Guten Tag. [(Beifall bei der SPD)] Weiter. [Präsident Dr. X::] Ende.")
    assert text == "Guten Tag. [I-1] Weiter. [I-2] Ende."
    assert [i["type"] for i in ints] == ["kommentar", "name"]
    assert ints[0]["text"] == "Beifall bei der SPD" and ints[1]["text"] == "Präsident Dr. X"

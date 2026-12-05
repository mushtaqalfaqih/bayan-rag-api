import unittest

from starlette.testclient import TestClient

from app.api.documents import document_store, rag_index
from app.main import app


def make_pdf(pages):
    objs = []
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(len(pages)))
    objs.append("<< /Type /Catalog /Pages 2 0 R >>")
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>")
    font = 3 + 2 * len(pages)
    for i, text in enumerate(pages):
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents {4 + 2 * i} 0 R /Resources << /Font << /F1 {font} 0 R >> >> >>")
        stream = f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET"
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    objs.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out = "%PDF-1.4\n"
    offsets = []
    for n, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n{body}\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n"
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    return out.encode("latin-1")


class PdfUploadTestCase(unittest.TestCase):
    def setUp(self):
        self._reset()
        self.addCleanup(self._reset)
        self.client = TestClient(app)

    def _reset(self):
        document_store._documents.clear()
        document_store._next_id = 1
        rag_index._chunks = []
        rag_index._rebuild_index()

    def test_upload_keeps_real_page_numbers(self):
        pdf = make_pdf(["alpha first page", "bravo second page"])
        r = self.client.post("/documents/pdf", params={"title": "pdf"}, content=pdf)
        self.assertEqual(r.status_code, 201)
        self.assertEqual(r.json()["pages_count"], 2)
        found = self.client.get("/documents/search", params={"q": "bravo second"}).json()
        self.assertEqual(found["results"][0]["page_number"], 2)

    def test_bad_pdf_and_missing_title_are_rejected(self):
        self.assertEqual(self.client.post("/documents/pdf", params={"title": "x"}, content=b"not a pdf").status_code, 400)
        self.assertEqual(self.client.post("/documents/pdf", params={"title": "x"}, content=b"").status_code, 400)
        pdf = make_pdf(["some text"])
        self.assertEqual(self.client.post("/documents/pdf", content=pdf).status_code, 400)
        self.assertEqual(self.client.get("/documents").json()["count"], 0)


if __name__ == "__main__":
    unittest.main()

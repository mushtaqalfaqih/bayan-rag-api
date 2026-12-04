import unittest

from starlette.testclient import TestClient

from app.main import app


class UiTestCase(unittest.TestCase):
    def test_ui_serves_html(self):
        response = TestClient(app).get("/ui")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])
        self.assertIn("<html", response.text)


if __name__ == "__main__":
    unittest.main()

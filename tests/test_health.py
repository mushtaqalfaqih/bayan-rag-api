import unittest

from starlette.testclient import TestClient

from app.main import app


class HealthEndpointTestCase(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_root_endpoint(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["service"], "bayan-rag-api")

    def test_health_endpoint(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_not_found_returns_unified_error(self):
        response = self.client.get("/non-existent")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(
            response.json(),
            {"error": {"status_code": 404, "detail": "Not Found"}},
        )


if __name__ == "__main__":
    unittest.main()

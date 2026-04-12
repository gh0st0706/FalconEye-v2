from __future__ import annotations

import io
import unittest

from server import app


class VercelServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = app.test_client()

    def test_health_route(self) -> None:
        response = self.client.get("/api/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["status"], "ok")
        self.assertEqual(response.json["runtime"], "flask")

    def test_root_dashboard_renders(self) -> None:
        response = self.client.get("/")
        body = response.get_data(as_text=True)

        self.assertEqual(response.status_code, 200)
        self.assertIn("FalconEye Vercel Diagnostics", body)
        self.assertIn("Download Processed CSV", body)

    def test_csv_upload_uses_uploaded_source(self) -> None:
        response = self.client.post(
            "/",
            data={
                "telemetry_csv": (
                    io.BytesIO(b"time,engine_temp,rpm\n0,120,1400\n1,125,1450\n2,131,1500\n"),
                    "engine.csv",
                ),
                "stream_chunk": "20",
                "anomaly_threshold": "3.0",
            },
            content_type="multipart/form-data",
        )
        body = response.get_data(as_text=True)

        self.assertEqual(response.status_code, 200)
        self.assertIn("UPLOADED CSV", body)
        self.assertIn("engine_processed.csv", body)


if __name__ == "__main__":
    unittest.main()

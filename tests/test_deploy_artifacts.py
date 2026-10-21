import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class DeployArtifactsTest(unittest.TestCase):
    def test_docker_artifacts_reference_project_entrypoints(self):
        dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")

        self.assertIn("requirements.txt", dockerfile)
        self.assertIn("EXPOSE 8000 8010 50051", dockerfile)
        self.assertIn("scripts/start_dashboard.sh", dockerfile)
        self.assertIn("serving/server.py", compose)
        self.assertIn("serving/grpc_server.py", compose)
        self.assertIn("serving/train_dashboard.py", compose)
        self.assertIn("50051:50051", compose)
        self.assertIn("runs:/app/runs", compose)

    def test_helper_scripts_cover_serving_dashboard_and_validation(self):
        expected = {
            "scripts/start_serving.sh": ["serving/server.py", "--model_json", "--model_npz"],
            "scripts/start_grpc_serving.sh": ["serving/grpc_server.py", "--model_json", "--model_npz", "--max_workers"],
            "scripts/start_dashboard.sh": ["serving/train_dashboard.py", "--runs_dir"],
            "scripts/generate_demo_run.sh": ["examples/phase4_dashboard_demo.py", "--runs-dir"],
            "scripts/validate_deploy.sh": ["py_compile", "unittest"],
        }
        for rel_path, snippets in expected.items():
            text = (ROOT / rel_path).read_text(encoding="utf-8")
            for snippet in snippets:
                self.assertIn(snippet, text, rel_path)

    def test_kubernetes_manifests_define_required_resources(self):
        k8s = ROOT / "deploy" / "k8s"
        expected_files = [
            "namespace.yaml",
            "configmap.yaml",
            "pvc.yaml",
            "serving-deployment.yaml",
            "serving-service.yaml",
            "grpc-serving-deployment.yaml",
            "grpc-serving-service.yaml",
            "dashboard-deployment.yaml",
            "dashboard-service.yaml",
            "train-demo-job.yaml",
            "train-demo-cronjob.yaml",
            "kustomization.yaml",
        ]
        for name in expected_files:
            self.assertTrue((k8s / name).exists(), name)

        serving = (k8s / "serving-deployment.yaml").read_text(encoding="utf-8")
        grpc_serving = (k8s / "grpc-serving-deployment.yaml").read_text(encoding="utf-8")
        grpc_service = (k8s / "grpc-serving-service.yaml").read_text(encoding="utf-8")
        dashboard = (k8s / "dashboard-deployment.yaml").read_text(encoding="utf-8")
        job = (k8s / "train-demo-job.yaml").read_text(encoding="utf-8")
        kustomization = (k8s / "kustomization.yaml").read_text(encoding="utf-8")

        self.assertIn("serving/server.py", serving)
        self.assertIn("containerPort: 8000", serving)
        self.assertIn("serving/grpc_server.py", grpc_serving)
        self.assertIn("containerPort: 50051", grpc_serving)
        self.assertIn("port: 50051", grpc_service)
        self.assertIn("serving/train_dashboard.py", dashboard)
        self.assertIn("containerPort: 8010", dashboard)
        self.assertIn("examples/phase4_dashboard_demo.py", job)
        self.assertIn("grpc-serving-deployment.yaml", kustomization)
        self.assertIn("grpc-serving-service.yaml", kustomization)
        self.assertIn("train-demo-cronjob.yaml", kustomization)

    def test_kubeflow_pipeline_and_docs_exist(self):
        pipeline = (ROOT / "deploy" / "kubeflow" / "hytorch_pipeline.py").read_text(encoding="utf-8")
        readme = (ROOT / "deploy" / "kubeflow" / "README.md").read_text(encoding="utf-8")
        guide = (ROOT / "docs" / "docker_kubernetes_kubeflow_guide.md").read_text(encoding="utf-8")

        self.assertIn("@dsl.pipeline", pipeline)
        self.assertIn("generate_demo_run", pipeline)
        self.assertIn("Kubeflow", readme)
        self.assertIn("Docker", guide)
        self.assertIn("Kubernetes", guide)
        self.assertIn("Kubeflow", guide)


if __name__ == "__main__":
    unittest.main()

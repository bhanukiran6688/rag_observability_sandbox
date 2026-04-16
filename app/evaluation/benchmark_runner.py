from pathlib import Path

from app.evaluation.evaluator import Evaluator
from app.schemas.evals import EvalRunConfig, EvalRunResult
from app.utils.file_io import write_json_file


class BenchmarkRunner:
    def __init__(self, evaluator: Evaluator, output_dir: Path) -> None:
        self.evaluator = evaluator
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run_from_question_bank(self, question_bank_path: Path, config: EvalRunConfig) -> EvalRunResult:
        questions = self.evaluator.load_question_bank(question_bank_path)
        result = self.evaluator.run(questions=questions, config=config)
        self._save_run_result(result)
        return result

    def _save_run_result(self, result: EvalRunResult) -> None:
        output_path = self.output_dir / f"{result.run_id}.json"
        write_json_file(output_path, result.model_dump(mode="json"))
    
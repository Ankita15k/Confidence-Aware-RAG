import logging
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException

from backend.app.schemas.api import ExperimentRunRequest
from backend.app.services.database import (
    get_experiment as db_get_experiment,
    list_experiments as db_list_experiments,
    save_experiment,
)
from experiments.evaluation.runner import (
    DEFAULT_CONFIG,
    DEFAULT_DATASET,
    run_evaluation,
)


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/experiments", tags=["Experiments"])


@router.get("")
@router.get("/")
async def list_experiments():
    experiments = db_list_experiments()
    return {
        "experiments": experiments,
        "count": len(experiments),
    }


@router.post("/run")
async def run_experiment(request: ExperimentRunRequest):
    dataset_path = Path(request.dataset_path) if request.dataset_path else DEFAULT_DATASET
    config_path = Path(request.config_path) if request.config_path else DEFAULT_CONFIG

    if not dataset_path.exists():
        raise HTTPException(
            status_code=400,
            detail=f"Dataset file not found: {dataset_path}",
        )
    if not config_path.exists():
        raise HTTPException(
            status_code=400,
            detail=f"Config file not found: {config_path}",
        )

    experiment_id = uuid.uuid4().hex
    try:
        run_result = run_evaluation(
            limit=request.limit,
            dataset_path=dataset_path,
            config_path=config_path,
            include_unanswerable=request.include_unanswerable,
            enable_generation=request.enable_generation,
            save_run=True,
            run_name=request.experiment_name.replace(" ", "_"),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Experiment run %s failed", experiment_id)
        raise HTTPException(
            status_code=500,
            detail="Experiment execution failed due to an internal error.",
        ) from exc

    config_summary = {
        "limit": request.limit,
        "include_unanswerable": request.include_unanswerable,
        "enable_generation": request.enable_generation,
        "config_path": str(config_path),
        "indexed_evidence_count": run_result.get("indexed_evidence_count"),
        "evaluation_records": run_result.get("evaluation_records"),
    }

    save_experiment(
        experiment_id=experiment_id,
        experiment_name=request.experiment_name,
        dataset_name=str(dataset_path),
        status="completed",
        config=config_summary,
        metrics=run_result.get("summaries", {}),
        run_dir=run_result.get("run_dir"),
    )

    return {
        "experiment_id": experiment_id,
        "experiment_name": request.experiment_name,
        "status": "completed",
        "dataset": str(dataset_path),
        "config": config_summary,
        "metrics": run_result.get("summaries", {}),
        "run_dir": run_result.get("run_dir"),
    }


@router.get("/{experiment_id}")
async def get_experiment(experiment_id: str):
    experiment = db_get_experiment(experiment_id)
    if experiment is None:
        raise HTTPException(
            status_code=404,
            detail="Experiment not found.",
        )
    return experiment

from __future__ import annotations


def apply_scheduler(pipe, scheduler_name: str):
    scheduler_name = (scheduler_name or "default").lower()
    if scheduler_name == "default":
        return pipe

    from diffusers import DDIMScheduler, DPMSolverMultistepScheduler, EulerDiscreteScheduler

    scheduler_map = {
        "ddim": DDIMScheduler,
        "dpm_solver": DPMSolverMultistepScheduler,
        "dpm": DPMSolverMultistepScheduler,
        "euler": EulerDiscreteScheduler,
    }
    if scheduler_name not in scheduler_map:
        raise ValueError(
            f"Unsupported scheduler '{scheduler_name}'. "
            f"Choose from: {sorted(scheduler_map.keys()) + ['default']}"
        )

    pipe.scheduler = scheduler_map[scheduler_name].from_config(pipe.scheduler.config)
    return pipe

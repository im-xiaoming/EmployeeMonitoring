"""WorkSight MViT activity model (WorkSight method). CC BY-NC 4.0: non-commercial only."""
from dataclasses import dataclass

ACTIVITY_LABELS = ("eating", "sitting_idle", "sleeping", "using_phone", "walking", "working")  # WorkSight's classes


@dataclass
class Activity:
    # When on, WorkSight alone decides the state (working -> working; phone / idle / sleeping / eating / walking ->
    # not working); pose and desk are not used and an uncertain label keeps the previous state.
    activity: bool = False
    activity_model: str = "models/worksight"
    activity_every: float = 3              # seconds between re-labelling one person (one pass: ~1.3 s on CPU beside the detector)
    activity_threshold: float = 0.6        # a label below this probability is "uncertain" and keeps the previous state
    activity_working: str = "working"      # activities that count as working; all others = not working

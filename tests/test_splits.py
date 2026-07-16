from sadkt.splits import patient_disjoint_split


def test_patient_split_is_deterministic_and_disjoint() -> None:
    patient_ids = ["p1", "p2", "p1", "p3", "p4"]
    first = patient_disjoint_split(patient_ids)
    second = patient_disjoint_split(reversed(patient_ids))
    assert first == second
    assert set(first) == {"p1", "p2", "p3", "p4"}
    assert set(first.values()) <= {"train", "validation", "test"}

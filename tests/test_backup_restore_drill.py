from scripts.r2_backup_restore_test import run_r2_round_trip


class FakeStorage:
    def __init__(self):
        self.values = {}

    def put_bytes(self, key, payload, **_kwargs):
        self.values[key] = payload

    def get_bytes(self, key):
        return self.values[key]

    def delete_object(self, key):
        self.values.pop(key, None)


def test_backup_restore_round_trip_verifies_payload_and_cleans_up():
    storage = FakeStorage()
    report = run_r2_round_trip(storage)
    assert report["ready"] is True
    assert storage.values == {}

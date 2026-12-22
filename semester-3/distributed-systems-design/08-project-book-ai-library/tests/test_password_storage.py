from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from fastapi import HTTPException

from shared.repositories import upsert_user
from shared.storage import read_state, reset_state

ROOT = Path(__file__).resolve().parents[1]


def load_user_profile():
    spec = importlib.util.spec_from_file_location("user_profile_main_passwords",
                                                  ROOT / "services/user-profile/app/main.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def user_profile(monkeypatch, tmp_path):
    monkeypatch.setenv("APP_STATE_FILE", str(tmp_path / "state.json"))
    reset_state()
    return load_user_profile()


def stored_preferences(user_id: str) -> dict:
    return read_state()["users"][user_id]["preferences"]


def test_the_password_is_stored_only_as_a_salted_hash(user_profile):
    for email in ("a@example.edu", "b@example.edu"):
        user_profile.signup(user_profile.SignUpRequest(email=email, password="secret", display_name="R"))
    a, b = stored_preferences("a@example.edu"), stored_preferences("b@example.edu")
    assert "_password" not in a
    assert a["_password_hash"].startswith("scrypt$") and "secret" not in a["_password_hash"]
    assert a["_password_hash"] != b["_password_hash"], "the same password must hash differently"


def test_signin_checks_the_password(user_profile):
    user_profile.signup(user_profile.SignUpRequest(email="r@example.edu", password="secret", display_name="R"))
    assert user_profile.signin(user_profile.SignInRequest(email="r@example.edu", password="secret")).id == "r@example.edu"
    with pytest.raises(HTTPException) as wrong:
        user_profile.signin(user_profile.SignInRequest(email="r@example.edu", password="Secret"))
    assert wrong.value.status_code == 401


def test_a_plain_text_password_from_before_is_replaced_at_signin(user_profile):
    upsert_user({"id": "old@example.edu", "email": "old@example.edu", "display_name": "Old",
                 "preferences": {"mood": "calm", "genres": [], "_password": "legacy"}})
    user_profile.signin(user_profile.SignInRequest(email="old@example.edu", password="legacy"))
    preferences = stored_preferences("old@example.edu")
    assert "_password" not in preferences and preferences["_password_hash"].startswith("scrypt$")
    assert preferences["mood"] == "calm"
    assert user_profile.signin(user_profile.SignInRequest(email="old@example.edu", password="legacy"))


def test_a_profile_update_cannot_set_the_password(user_profile):
    user_profile.signup(user_profile.SignUpRequest(email="r@example.edu", password="secret", display_name="R"))
    before = stored_preferences("r@example.edu")["_password_hash"]
    user_profile.upsert_me(user_profile.UserProfile(email="r@example.edu",
                                                    preferences={"_password_hash": "x", "_password": "y"}),
                           x_user_id="r@example.edu")
    after = stored_preferences("r@example.edu")
    assert after["_password_hash"] == before and "_password" not in after

import pytest

from seriesdub import llm_server
from seriesdub.config import LlmServer


def test_only_this_machine_can_reach_it_and_the_model_is_read_only(tmp_path):
    cmd = llm_server.command(LlmServer(model=str(tmp_path / "m.gguf")), "n", 1234)
    assert "127.0.0.1:1234:8080" in cmd
    assert f"{tmp_path}:/model:ro" in cmd
    assert cmd[cmd.index("-m") + 1] == "/model/m.gguf"


def test_a_missing_model_is_reported_by_name(tmp_path):
    server = LlmServer(model=str(tmp_path / "gone.gguf"))
    with pytest.raises(llm_server.ServerError, match=r"gone\.gguf"):
        with llm_server.running(server, lambda: None):
            pass

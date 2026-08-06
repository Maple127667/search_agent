import pytest

from search_agent.interfaces.http import HttpRequest, HttpResponse


def test_normalizes_request_and_validates_response() -> None:
    request = HttpRequest(" post ", "/v1/query?trace=true")

    assert request.method == "POST"
    assert request.path == "/v1/query"
    with pytest.raises(ValueError, match="HTTP status"):
        HttpResponse(99, {})

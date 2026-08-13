import pytest

from search_agent.interfaces.http import HttpRequest, HttpResponse


def test_normalizes_request_and_validates_response() -> None:
    request = HttpRequest(" post ", "/v1/query?trace=true")

    assert request.method == "POST"
    assert request.path == "/v1/query"
    assert request.query == (("trace", "true"),)
    with pytest.raises(ValueError, match="HTTP status"):
        HttpResponse(99, {})


def test_rejects_unbounded_query_field_count() -> None:
    target = "/v1/corpus/overview?" + "&".join(f"p{i}=1" for i in range(17))
    with pytest.raises(ValueError, match="fields"):
        HttpRequest("GET", target)

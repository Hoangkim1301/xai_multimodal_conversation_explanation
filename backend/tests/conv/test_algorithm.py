from src.conv.algorithm import find_missing_arguments


class TestFindMissingArguments:

    def test_returns_missing_keys(self):
        result = find_missing_arguments({}, "get_prediction")
        assert "instance" in result

    def test_returns_empty_when_all_present(self):
        result = find_missing_arguments(
            {"instance": {"sepal_length": 5.1}},
            "get_prediction",
        )
        assert result == []

    def test_ignores_unknown_spec(self):
        result = find_missing_arguments({}, "nonexistent_function")
        assert result == []

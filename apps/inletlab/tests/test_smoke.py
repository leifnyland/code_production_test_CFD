"""Package import smoke test."""


def test_import() -> None:
    import inletlab

    assert inletlab.__doc__

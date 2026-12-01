from scripts.evaluate import print_report


def test_print_report(capsys):
    report = {
        "documents": [
            {
                "filename": "blender_passport.pdf",
                "status": "approved",
                "characteristics_accuracy": 0.75,
                "citation_accuracy": 1.0,
            },
            {
                "filename": "boiler_scan.pdf",
                "status": "skipped",
                "characteristics_accuracy": None,
                "citation_accuracy": None,
            },
        ],
        "summary": {
            "mean_characteristics_accuracy": 0.75,
            "mean_citation_accuracy": 1.0,
        },
    }

    print_report(report)

    output = capsys.readouterr().out

    assert "blender_passport.pdf" in output
    assert "boiler_scan.pdf" in output
    assert "approved" in output
    assert "skipped" in output
    assert "75.00%" in output
    assert "100.00%" in output
    assert "N/A" in output
    assert "Среднее" in output

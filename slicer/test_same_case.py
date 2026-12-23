"""Slicer integration smoke test. Paths are supplied through environment variables."""
import os
import json
import traceback
from pathlib import Path
import slicer

report = Path(os.environ['ALVEOPLANE_TEST_REPORT'])
try:
    volume = slicer.util.loadVolume(os.environ['ALVEOPLANE_TEST_IMAGE'])
    slicer.util.selectModule('AlveoPlaneReview')
    w = slicer.modules.alveoplanereview.widgetRepresentation().self()
    w.volume.setCurrentNode(volume)
    w.jsonPath.currentPath = os.environ['ALVEOPLANE_TEST_JSON']
    w.showResults()
    w.tooth.setCurrentText('32')
    w.fold.setCurrentText('0')
    w.showPlane()
    w.showEndpoints()
    anchors = slicer.util.getNode('AlveoPlane_predicted_anchors')
    assert anchors.GetNumberOfControlPoints() == 12
    lines = slicer.util.getNodesByClass('vtkMRMLMarkupsLineNode')
    assert len(lines) == 2 and all(x.GetNumberOfControlPoints() == 2 for x in lines)
    report.write_text(json.dumps({'status':'PASS','anchors':12,'endpoint_lines':2,'plane_fold':0,'tooth_fdi':32}),encoding='utf-8')
except Exception:
    report.write_text(json.dumps({'status':'FAIL','error':traceback.format_exc()}),encoding='utf-8')
finally:
    slicer.app.exit(0)

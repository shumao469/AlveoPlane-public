"""Review of bound research predictions; no inference is performed here."""
import os
import qt
import ctk
import vtk
import slicer
from slicer.ScriptedLoadableModule import ScriptedLoadableModule, ScriptedLoadableModuleWidget
from review_contract import read_bound_predictions, lps_to_ras, single_fold_plane

class AlveoPlaneReview(ScriptedLoadableModule):
    def __init__(self, parent):
        super().__init__(parent)
        parent.title = 'AlveoPlane prediction review'
        parent.categories = ['CBCT Research']
        parent.dependencies = ['Markups']
        parent.helpText = 'Research use: anchors are model predictions, not anatomical truth or segmentation.'

class AlveoPlaneReviewWidget(ScriptedLoadableModuleWidget):
    def setup(self):
        super().setup()
        self.layout.addWidget(qt.QLabel('Research only: verify source image and every result.\nMarkers indicate FDI model anchors, not segmented teeth.'))
        form = qt.QFormLayout()
        self.layout.addLayout(form)
        self.volume = slicer.qMRMLNodeComboBox()
        self.volume.nodeTypes = ['vtkMRMLScalarVolumeNode']
        self.volume.addEnabled = False
        self.volume.noneEnabled = True
        self.volume.setMRMLScene(slicer.mrmlScene)
        form.addRow('Loaded CBCT:', self.volume)
        self.jsonPath = ctk.ctkPathLineEdit()
        self.jsonPath.filters = ctk.ctkPathLineEdit.Files
        form.addRow('Prediction JSON:', self.jsonPath)
        button = qt.QPushButton('Verify SHA-256 and show FDI anchors')
        self.layout.addWidget(button)
        button.connect('clicked(bool)', self.showResults)
        self.tooth = qt.QComboBox()
        self.tooth.addItems([str(f) for f in (11,12,13,21,22,23,31,32,33,41,42,43)])
        form.addRow('FDI for plane:', self.tooth)
        self.fold = qt.QComboBox()
        self.fold.addItems(['0','1','2','3','4'])
        form.addRow('Individual fold:', self.fold)
        plane_button = qt.QPushButton('Show fold P and ±0.2 mm neighbours')
        self.layout.addWidget(plane_button)
        plane_button.connect('clicked(bool)', self.showPlane)
        endpoint_button = qt.QPushButton('Show stored D/F endpoints for selected fold')
        self.layout.addWidget(endpoint_button)
        endpoint_button.connect('clicked(bool)', self.showEndpoints)
        self.detail = qt.QTextEdit()
        self.detail.readOnly = True
        self.layout.addWidget(self.detail)
        self.layout.addStretch(1)

    def showResults(self):
        try:
            node = self.volume.currentNode()
            if not node or not node.GetStorageNode() or not node.GetStorageNode().GetFileName():
                raise ValueError('Select a file-backed, original CBCT volume.')
            filename = node.GetStorageNode().GetFileName()
            data = read_bound_predictions(self.jsonPath.currentPath, filename)
            if node.GetParentTransformNode():
                raise ValueError('Remove parent transform before review; coordinates are in native physical space.')
            marks = slicer.mrmlScene.AddNewNodeByClass('vtkMRMLMarkupsFiducialNode', 'AlveoPlane_predicted_anchors')
            marks.CreateDefaultDisplayNodes()
            marks.GetDisplayNode().SetSelectedColor(0.0, 0.65, 0.8)
            marks.GetDisplayNode().SetTextScale(1.1)
            lines = ['LPS coordinates mapped to RAS; verify tooth identity and source images.', 'Research output; not a tooth segmentation or diagnostic ground truth.']
            for row in sorted(data['teeth'], key=lambda x:x['tooth_fdi']):
                pos = lps_to_ras(row['mean_detector_anchor_lps_mm'])
                i = marks.AddControlPointWorld(vtk.vtkVector3d(*pos))
                marks.SetNthControlPointLabel(i, 'FDI %d' % row['tooth_fdi'])
                lines.append('FDI %d   D %.2f mm   F %.2f mm   P(F) %.3f' % (row['tooth_fdi'], row['D_pred_length_mm'], row['F_pred_length_mm'], row['F_probability']))
            marks.SetLocked(True)
            self.detail.setPlainText('\n'.join(lines))
        except Exception as exc:
            slicer.util.errorDisplay(str(exc))

    def showPlane(self):
        try:
            node = self.volume.currentNode()
            if not node or not node.GetStorageNode() or not node.GetStorageNode().GetFileName() or node.GetParentTransformNode():
                raise ValueError('Select the original file-backed volume without a parent transform.')
            data = read_bound_predictions(self.jsonPath.currentPath, node.GetStorageNode().GetFileName())
            center, normal, transverse = single_fold_plane(data, int(self.tooth.currentText), int(self.fold.currentText))
            slicer.util.setSliceViewerLayers(background=node)
            layout = slicer.app.layoutManager()
            for view, offset in [('Red',-0.2),('Yellow',0.0),('Green',0.2)]:
                point = [center[i] + offset*normal[i] for i in range(3)]
                slice_node = layout.sliceWidget(view).mrmlSliceNode()
                slice_node.SetSliceToRASByNTP(*(normal + transverse + point + [0]))
                slice_node.UpdateMatrices()
            self.detail.setPlainText('FDI %s, fold %s: Red P−0.2 mm; Yellow P; Green P+0.2 mm.\nSlicer viewing is a reformat, not the model input pixel-grid replay; inspect the anatomy and full source image.' % (self.tooth.currentText,self.fold.currentText))
        except Exception as exc:
            slicer.util.errorDisplay(str(exc))

    def showEndpoints(self):
        try:
            node = self.volume.currentNode()
            if not node or not node.GetStorageNode() or not node.GetStorageNode().GetFileName() or node.GetParentTransformNode():
                raise ValueError('Select the original file-backed volume without a parent transform.')
            data = read_bound_predictions(self.jsonPath.currentPath, node.GetStorageNode().GetFileName())
            rows = [r for r in data['per_fold'] if r['tooth_fdi']==int(self.tooth.currentText) and r['fold']==int(self.fold.currentText)]
            if len(rows)!=1: raise ValueError('Missing unique fold prediction.')
            row=rows[0]
            for task,color in [('D',(0.1,0.75,1.0)),('F',(1.0,0.5,0.1))]:
                points=row.get(task+'_endpoints_lps_mm')
                if not isinstance(points,list) or len(points)!=2: raise ValueError('Export physical endpoints first.')
                line=slicer.mrmlScene.AddNewNodeByClass('vtkMRMLMarkupsLineNode','AlveoPlane_'+task+'_prediction')
                for point in points:
                    line.AddControlPointWorld(vtk.vtkVector3d(*lps_to_ras(point)))
                line.CreateDefaultDisplayNodes();line.GetDisplayNode().SetSelectedColor(*color);line.SetLocked(True)
            self.detail.setPlainText('Stored model endpoints for the selected fold. D cyan; F orange. Review against the source anatomy.')
        except Exception as exc:
            slicer.util.errorDisplay(str(exc))

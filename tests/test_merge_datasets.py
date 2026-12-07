import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from merge_datasets import bbox_line_to_seg_line, merge_datasets, parse_voc_xml_to_seg_lines


class MergeDatasetsTests(unittest.TestCase):
    def test_bbox_line_to_seg_line_converts_box_and_keeps_polygon(self):
        seg = bbox_line_to_seg_line("2 0.5 0.5 0.4 0.2")
        self.assertIsNotNone(seg)
        parts = seg.split()
        self.assertEqual(parts[0], "0")
        self.assertEqual(len(parts), 9)  # cls + 4 xy pairs
        self.assertAlmostEqual(float(parts[1]), 0.3, places=4)
        self.assertAlmostEqual(float(parts[2]), 0.4, places=4)
        self.assertAlmostEqual(float(parts[5]), 0.7, places=4)
        self.assertAlmostEqual(float(parts[6]), 0.6, places=4)

        poly = bbox_line_to_seg_line("1 0.1 0.1 0.2 0.1 0.2 0.3")
        self.assertEqual(poly, "0 0.1 0.1 0.2 0.1 0.2 0.3")

    def test_parse_voc_xml_extracts_polygons_and_severity(self):
        with tempfile.TemporaryDirectory() as td:
            xp = Path(td) / "sample.xml"
            xp.write_text(
                "<annotation><filename>img1.jpg</filename><size><width>200</width><height>100</height></size>"
                "<object><name>major_pothole</name><bndbox><xmin>20</xmin><ymin>10</ymin><xmax>100</xmax><ymax>60</ymax></bndbox></object>"
                "</annotation>"
            )
            fname, lines, sevs = parse_voc_xml_to_seg_lines(xp)
            self.assertEqual(fname, "img1.jpg")
            self.assertEqual(len(lines), 1)
            self.assertEqual(sevs, [("high", (20, 10, 100, 60))])

    def test_merge_combines_pothrgbd_mwpd_voc_and_negatives(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            proc = td / "processed"
            mwpd = td / "raw_mwpd" / "MWPD"
            voc = td / "raw_voc"
            neg = td / "raw_neg"
            out = td / "combined"

            img = np.zeros((64, 64, 3), dtype=np.uint8)
            for sp in ("train", "val", "test"):
                (proc / "images" / sp).mkdir(parents=True)
                (proc / "labels" / sp).mkdir(parents=True)
                cv2.imwrite(str(proc / "images" / sp / f"p_{sp}.jpg"), img)
                (proc / "labels" / sp / f"p_{sp}.txt").write_text("0 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.5\n")
            (proc / "dataset.yaml").write_text("names:\n  0: pothole\n")

            for sp in ("train", "valid", "test"):
                (mwpd / sp / "images").mkdir(parents=True)
                (mwpd / sp / "labels").mkdir(parents=True)
                cv2.imwrite(str(mwpd / sp / "images" / f"m_{sp}.jpg"), img)
                (mwpd / sp / "labels" / f"m_{sp}.txt").write_text("0 0.5 0.5 0.2 0.2\n")

            (voc / "images").mkdir(parents=True)
            (voc / "annotations").mkdir(parents=True)
            for i in range(4):
                cv2.imwrite(str(voc / "images" / f"v_{i}.jpg"), img)
                (voc / "annotations" / f"v_{i}.xml").write_text(
                    f"<annotation><filename>v_{i}.jpg</filename><size><width>64</width><height>64</height></size>"
                    "<object><name>minor_pothole</name><bndbox><xmin>8</xmin><ymin>8</ymin><xmax>32</xmax><ymax>32</ymax></bndbox></object></annotation>"
                )

            neg.mkdir(parents=True)
            cv2.imwrite(str(neg / "clean_road.jpg"), img)

            counts = merge_datasets(proc, td / "raw_mwpd", voc, neg, out)
            self.assertTrue((out / "dataset.yaml").is_file())
            self.assertTrue((out / "mwpd_dataset.yaml").is_file())
            self.assertEqual(counts["train"]["pothrgbd_images"], 1)
            self.assertEqual(counts["train"]["mwpd_images"], 1)
            # Verify MWPD box was converted to 4-point polygon (9 tokens)
            mwpd_lbl = (out / "labels" / "train" / "mwpd_m_train.txt").read_text().strip().split()
            self.assertEqual(len(mwpd_lbl), 9)
            # Verify negative image has empty label file
            self.assertEqual((out / "labels" / "val" / "neg_00000_clean_road.txt").read_text(), "")

            # Also verify Roboflow polygon dataset merge + polygons_only exclusion
            rf = td / "raw_rfseg"
            for sp in ("train", "valid"):
                (rf / sp / "images").mkdir(parents=True)
                (rf / sp / "labels").mkdir(parents=True)
                cv2.imwrite(str(rf / sp / "images" / f"rf_{sp}.jpg"), img)
                (rf / sp / "labels" / f"rf_{sp}.txt").write_text("0 0.2 0.2 0.6 0.2 0.6 0.6 0.2 0.6\n")
            counts_poly = merge_datasets(proc, td / "raw_mwpd", voc, neg, td / "poly_only", roboflow_seg_root=rf, polygons_only=True)
            self.assertEqual(counts_poly["train"]["roboflow_seg_images"], 1)
            self.assertEqual(counts_poly["val"]["roboflow_seg_images"], 1)
            self.assertEqual(counts_poly["train"]["mwpd_images"], 0)
            self.assertEqual(counts_poly["train"]["voc_images"], 0)


if __name__ == "__main__":
    unittest.main()

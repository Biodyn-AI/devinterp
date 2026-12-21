from unittest import TestCase
from xml.etree import ElementTree
from plot import draw

class PlotTest(TestCase):
    def test_components_and_example(self):
        svg=draw()
        ElementTree.fromstring(svg)
        self.assertIn('126.7',svg)
        self.assertIn('190.8',svg)
        self.assertIn('45.7',svg)
        self.assertEqual(svg.count('<circle'),12)

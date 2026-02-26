""" Panel classification Interface """

from collections import OrderedDict
import json
import numpy as np


class PanelClasses():
    """ Interface to access panel classification by role """

    def __init__(self,  classes_file=None, classes_list=False):

        self.filename = classes_file

        if not classes_list:
            with open(classes_file, 'r') as f:
                print(f'{self.__class__.__name__}::INFO::Loading panel classes from file: ', classes_file)
                # preserve the order of classes names
                self.classes = json.load(f, object_pairs_hook=OrderedDict)
        else:
            self.classes = classes_list

        # NOTE: now panel name == class name => mapping is simpler
        self.panel_to_idx = {}
        for idx, class_name in enumerate(self.classes):
            self.panel_to_idx[class_name] = idx

    def __len__(self):
        return len(self.classes)

    def class_idx(self, panel):
        """
            Return idx of class for given panel (name) from given template(name)
        """
        return self.panel_to_idx[panel]

    def class_name(self, idx):
        return self.classes[idx]

    def map(self, panel_list):
        """Map the list of panels for to the given list"""

        out_list = np.empty(len(panel_list))
        for idx, panel in enumerate(panel_list):
            if 'stitch' in  panel:
                out_list[idx] = -1
                print(f'{self.__class__.__name__}::Warning::Mapping stitch label')
            else:
                out_list[idx] = self.panel_to_idx[panel]

        return out_list

    def save_to(self, path):
        with open(path, 'w') as f:
            json.dump(self.classes, f, indent=2)

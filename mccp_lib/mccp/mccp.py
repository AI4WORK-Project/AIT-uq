from mccp_lib.inference.inference_sampler import sampling, dynamic_inference_sampling
from mccp_lib.mccp.evaluation import Evaluation
from mccp_lib.mccp.visualization import Visualization
from mccp_lib.mccp.mccp_classification import MCCPClassification
from mccp_lib.mccp.mccp_regression import MCCPRegression
from mccp_lib.mccp.mccp_detection import MCCPDetection
from mccp_lib.mccp.mccp_detection_bbox import MCCPDetectionBBox
from mccp_lib.datasets.loader import DatasetLoader
from mccp_lib.models.loader import Model
import mccp_lib.utils as utils

import numpy as np
import pandas as pd
import tqdm
import json
from typing import Union, List, Tuple, Optional, Any, Dict


class MCCP:

    def __init__(self,
                 patience: int = 10,
                 min_delta: float = 5e-4,
                 max_mc: int = 1000,
                 alpha: float = 0.05, 
                 k_reg: int = 5,
                 lam_reg: float = 0.01,
                 disallow_zero_sets: bool = False, 
                 rand: bool = False,
                 mode: str = "class",
                 gt_selection_method: str = "mean",
                 inference_mode: str = "mcdropout",
                 conformal_prediction_cls: str = "classthr",
                 conformal_prediction_bbox: str = "std",
                 conformal_prediction_condition: Optional[str] = None,
                 tta_config: Optional[Dict[str, Any]] = None,
                 out_det_filename: str = "detection_outputs.csv",
                 label_selection: str = "mode",
                 det_batch_size: int = 1) -> None:
        
        self.training_paths = None
        self.x_cal = None
        self.y_cal = None
        self.x_val = None
        self.y_val = None

        self.x_test = None
        self.y_test = None

        self.pred_model = None

        self.mode = mode
        self.inference_mode = inference_mode

        # --- MCCP parameters ---
        self.n_samples = 1
        self.patience = patience
        self.delta = min_delta
        self.max_mc = max_mc
        self.alpha = alpha

        self.k_reg = k_reg
        self.lam_reg = lam_reg

        self.disallow_zero_sets = disallow_zero_sets
        self.rand = rand

        self.q_hat = None
        self.reg_vec = None

        # --- Data-specific parameters ---
        self.gt_selection_method = gt_selection_method

        # --- Output parameters ---
        self.out_det_filename = out_det_filename

        self.results = {}

        self.data_loader = DatasetLoader()
        # --- For object detection, we also store the file paths of the data, for use in visualization and evaluation.
        self.datapath_x_cal = None
        self.datapath_y_cal = None
        self.datapath_x_val = None
        self.datapath_y_val = None

        # Widths and heights of the images in the dataset (for object detection)
        self.img_widths_test = []
        self.img_heights_test = []
        self.img_widths_cal = []
        self.img_heights_cal = []
        self.img_widths_val = []
        self.img_heights_val = []


        self.mccp = None
        self.tta_config = tta_config
        self.conformal_prediction_cls = conformal_prediction_cls
        self.conformal_prediction_bbox = conformal_prediction_bbox
        self.conformal_prediction_condition = conformal_prediction_condition
        self.label_selection = label_selection
        self.det_batch_size = max(1, int(det_batch_size))

        
        # Create the Evaluation object (and link back to this MCCP instance)
        self.evaluation = Evaluation(self)
        # Create the Visualization object (and link back to this MCCP instance)
        self.visualization = Visualization(self)
        return


    def load_cal_data(self, data_type: str, x_cal: Union[str, np.ndarray], y_cal: Union[str, np.ndarray]) -> None:
        if isinstance(x_cal, str):
            self.x_cal, self.y_cal = self.data_loader.load_data(data_type, 
                                                                data_path=x_cal, 
                                                                ann_path=y_cal)
            self.img_widths_cal = self.data_loader.img_widths
            self.img_heights_cal = self.data_loader.img_heights
        elif isinstance(x_cal, np.ndarray):
            self.x_cal = x_cal
            self.y_cal = y_cal
            # TODO: add the widths and heights of the calibration images to self.img_widths_cal and self.img_heights_cal
        self.y_cal = utils.proc_data.onehot2label(self.y_cal)
        self.n_samples = len(self.x_cal) # self.x_cal.shape[0]
        return
    

    def load_val_data(self, data_type: str, x_val: Union[str, np.ndarray], y_val: Optional[Union[str, np.ndarray]] = None) -> None:
        if isinstance(x_val, str):
            self.x_val, self.y_val = self.data_loader.load_data(data_type, 
                                                                data_path = x_val, 
                                                                ann_path = y_val)
            self.img_widths_val = self.data_loader.img_widths
            self.img_heights_val = self.data_loader.img_heights
        elif isinstance(x_val, np.ndarray):
            self.x_val = x_val
            self.y_val = y_val
            # TODO: add the widths and heights of the validation images to self.img_widths_val and self.img_heights_val
        if y_val is not None:
            self.y_val = utils.proc_data.onehot2label(self.y_val)
        return


    def load_test_data(self, data_type: str, x_test: Union[str, np.ndarray, List[Any]], y_test: Union[str, np.ndarray, List[Any]]) -> None:
        if isinstance(x_test, str):
            self.x_test, self.y_test = self.data_loader.load_data(data_type, 
                                                                  data_path = x_test, 
                                                                  ann_path = y_test)
            self.img_widths_test = self.data_loader.img_widths
            self.img_heights_test = self.data_loader.img_heights
        elif isinstance(x_test, np.ndarray):
            self.x_test = x_test 
            self.y_test = y_test
            self.y_test = utils.proc_data.onehot2label(self.y_test)
            # TODO: add the widths and heights of the test images to self.img_widths_test and self.img_heights_test
        else: # list format
            # TODO: implement onehot2label for list format labels
            # TODO: add the widths and heights of the test images to self.img_widths_test and self.img_heights_test
            self.x_test = x_test
            self.y_test = y_test
        return


    def data_analysis(self, data: Any) -> None:
        self.data_loader.dataset_analysis(data)
        return

    
    def split_folds_loicv(self, n_folds: int = 1) -> None:
        """
        Split the test set into n_folds for leave-one-in cross-validation.
        """
        # TODO: add the split of the datapath in split_folds_loicv(), and make it available for the evaluation and visualization.
        try:
            self.x_val, self.y_val = \
                utils.proc_data.split_folds_loicv(self.x_val, self.y_val, n_folds=n_folds)
        except:
            print("No validation set provided. Skipping validation split into folds.")
        return


    def split_test_set(self, n_samples: int = 20) -> None:
        self.n_samples = n_samples
        if self.inference_mode == "no model":
            self.x_cal, self.y_cal, self.x_val, self.y_val, \
                self.datapath_x_cal, self.datapath_y_cal, self.datapath_x_val, \
                    self.datapath_y_val, self.img_widths_cal, self.img_heights_cal, \
                        self.img_widths_val, self.img_heights_val = \
                            utils.proc_data.split_test_set_with_batching(
                                self.x_test, self.y_test, n = self.n_samples, 
                                widths = self.img_widths_test, heights = self.img_heights_test
                                )
        else:
            self.x_cal, self.y_cal, self.x_val, self.y_val, \
                self.datapath_x_cal, self.datapath_y_cal, self.datapath_x_val, \
                    self.datapath_y_val, self.img_widths_cal, self.img_heights_cal, \
                        self.img_widths_val, self.img_heights_val = \
                            utils.proc_data.split_test_set(
                                self.x_test, self.y_test, n = self.n_samples, 
                                datapath_x = self.data_loader.datapath_x, 
                                datapath_y = self.data_loader.datapath_y,
                                widths = self.img_widths_test,
                                heights = self.img_heights_test
                                )
        self.y_cal = utils.proc_data.onehot2label(self.y_cal)
        self.y_val = utils.proc_data.onehot2label(self.y_val)
        return


    def load_model(self, model_path: str = "", model_type: str = "cnn") -> None:
        self.pred_model = Model(model_path=model_path, model_type=model_type)
        self.pred_model.set_model(model_path=model_path)
        print("Predictive model loaded.")
        return


    def save_qhat_in_file(self, filename: str = "") -> None:
        if self.q_hat is None:
            raise ValueError("q_hat is not computed yet. Please run calibration first.")

        if filename == "":
            filename = "qhatvalues.csv"
        elif not filename.lower().endswith(".csv"):
            filename = filename + ".csv"

        def serialize(value: Any) -> Any:
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, (np.integer, np.floating)):
                return value.item()
            return value

        rows = []
        for section_index, q_hat_section in enumerate(self.q_hat):
            if not isinstance(q_hat_section, dict):
                raise TypeError(
                    f"Expected q_hat[{section_index}] to be a dictionary, got {type(q_hat_section)}"
                )
            for key, value in q_hat_section.items():
                rows.append(
                    {
                        "section": section_index,
                        "key": json.dumps(serialize(key)),
                        "value": json.dumps(serialize(value)),
                    }
                )

        pd.DataFrame(rows).to_csv(filename, index=False)
        print(f"Saved q_hat values to: {filename}")
        return


    def load_qhat_from_file(self, filename:str = "") -> None:
        if filename == "":
            filename = "qhatvalues.csv"
        elif not filename.lower().endswith(".csv"):
            filename = filename + ".csv"

        def deserialize(text: str) -> Any:
            value = json.loads(text)
            if isinstance(value, list):
                return np.asarray(value)
            return value

        df = pd.read_csv(filename)
        if df.empty:
            self.q_hat = []
            return

        q_hat_sections: List[Dict[Any, Any]] = []
        for section_index in sorted(df["section"].unique()):
            section_df = df[df["section"] == section_index]
            section_data: Dict[Any, Any] = {}
            for _, row in section_df.iterrows():
                key = deserialize(str(row["key"]))
                value = deserialize(str(row["value"]))
                if isinstance(key, np.ndarray):
                    key = tuple(key.tolist())
                section_data[key] = value
            q_hat_sections.append(section_data)

        self.q_hat = q_hat_sections
        return
    

    def get_dynamic_predictions(self, x_data: Optional[Union[np.ndarray, List[Any]]] = None, 
                              y_data: Optional[Union[np.ndarray, List[Any]]] = None, 
                              inference_mode: str = "mcdropout", 
                              tta_config: Optional[Dict[str, Any]] = None, 
                              datapath_x: Optional[str] = None, 
                              datapath_y: Optional[str] = None, 
                              label_selection: str = "mode",
                              widths: Optional[List[float]] = None,
                              heights: Optional[List[float]] = None,
                              get_data: bool = False) -> Tuple[np.ndarray, np.ndarray, Any]:
            
        if inference_mode == "no model":
            # If we already have the predictive data, then that is formed into batches.
            # TODO: pass the widths/heights of the images to the sampling function, so that they can be used for 'boxsize'.
            montecarlo_predictions = []
            for batch in tqdm.tqdm(x_data):
                montecarlo_predictions_batch = sampling(batch, self.patience, 
                                                        self.delta, self.max_mc)
                montecarlo_predictions.append(montecarlo_predictions_batch)
            montecarlo_predictions = np.vstack(montecarlo_predictions)
            if y_data is not None:
                # compute the mean prediction over the batches
                batch_labels = []
                for batch in y_data:
                    label_ = utils.proc_data.groundtruth_selection(batch, 
                                                                   selection_method=self.gt_selection_method)
                    batch_labels.append(label_)
                batch_labels = np.asarray(batch_labels)
                y_data = np.vstack(batch_labels)
            return montecarlo_predictions, y_data, None, None
        else:
            montecarlo_predictions, y_data, montecarlo_img_path, montecarlo_data = \
                dynamic_inference_sampling(
                    x_data, self.patience, self.delta, self.max_mc, 
                    model=self.pred_model, 
                    y_test=y_data, 
                    inference_mode=inference_mode, 
                    tta_config=tta_config, 
                    datapath_x=datapath_x, 
                    dataset_type=self.data_loader.dataset_type,
                    data_format=self.data_loader.data_format, 
                    label_selection=label_selection,
                    det_batch_size=self.det_batch_size,
                    widths = widths, 
                    heights = heights,
                    get_data=get_data)
            return montecarlo_predictions, y_data, montecarlo_img_path, montecarlo_data
    

    def setup_mccp(self) -> None:
        if self.mode == 'class':
            self.mccp = MCCPClassification(self)
        elif self.mode == 'reg':
            self.mccp = MCCPRegression(self)
        elif self.mode == 'det':
            self.mccp = MCCPDetection(self, inference_mode=self.inference_mode, 
                                      tta_config=self.tta_config,
                                      conformal_prediction_cls=self.conformal_prediction_cls, 
                                      conformal_prediction_bbox=self.conformal_prediction_bbox,
                                      conformal_prediction_condition=self.conformal_prediction_condition,
                                      label_selection=self.label_selection)
        elif self.mode == 'det_bbox':
            self.mccp = MCCPDetectionBBox(self, inference_mode=self.inference_mode, 
                                          tta_config=self.tta_config,
                                          conformal_prediction_bbox=self.conformal_prediction_bbox,
                                          conformal_prediction_condition=self.conformal_prediction_condition,
                                          label_selection=self.label_selection)
        else:
            raise ValueError("Invalid mode. Choose from 'class', 'reg', or 'det'.")
        return


    def calibration(self) -> None:
        self.mccp.calibration()
        return
    

    def prediction(self) -> Any:
        results = self.mccp.prediction()
        return results

        
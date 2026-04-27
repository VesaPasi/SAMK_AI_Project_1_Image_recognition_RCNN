## Performs the final evaluation of the trained model

from pathlib import Path

import cv2  # pyright: ignore[reportMissingImports]
import torch
import torchvision.transforms.functional as F

from args import get_args
from model import build_model


CLASS_NAMES = {
	1: "chair",
}


def _resolve_backbone(checkpoint, fallback_backbone):
	checkpoint_args = checkpoint.get("args", {})
	if isinstance(checkpoint_args, dict):
		return checkpoint_args.get("backbone", fallback_backbone)
	return fallback_backbone


def load_best_model(args, device):
	checkpoint_path = Path(args.out_dir) / "best_model.pt"

	if not checkpoint_path.exists():
		raise FileNotFoundError(f"Best model checkpoint not found: {checkpoint_path}")

	checkpoint = torch.load(checkpoint_path, map_location=device)
	backbone = _resolve_backbone(checkpoint, args.backbone)
	model = build_model(backbone)
	state_dict = checkpoint.get("model_state_dict", checkpoint)
	model.load_state_dict(state_dict, strict=False)
	model.to(device)
	model.eval()
	print(f"Loaded best model from {checkpoint_path} using backbone {backbone}")
	return model


def run_webcam_inference(model, args, device):
	cap = cv2.VideoCapture(0)
	if not cap.isOpened():
		raise RuntimeError("Could not open webcam.")

	input_size = 512
	score_threshold = 0.5

	try:
		while True:
			success, frame = cap.read()
			if not success:
				continue

			frame = cv2.resize(frame, (input_size, input_size))
			rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
			image_tensor = F.to_tensor(rgb_frame).to(device)

			with torch.no_grad():
				predictions = model([image_tensor])[0]

			boxes = predictions["boxes"].detach().cpu().numpy()
			scores = predictions["scores"].detach().cpu().numpy()
			labels = predictions["labels"].detach().cpu().numpy()

			for box, score, label in zip(boxes, scores, labels):
				if score < score_threshold:
					continue

				class_name = CLASS_NAMES.get(int(label), f"class {int(label)}")
				x1, y1, x2, y2 = box.astype(int)
				cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
				cv2.putText(
					frame,
					f"{class_name}: {score:.2f}",
					(x1, max(y1 - 10, 0)),
					cv2.FONT_HERSHEY_SIMPLEX,
					0.5,
					(0, 255, 0),
					2,
				)

			cv2.putText(
				frame,
				"Press Q to quit",
				(10, 30),
				cv2.FONT_HERSHEY_SIMPLEX,
				0.8,
				(255, 255, 255),
				2,
			)

			cv2.imshow("Best Model Webcam Inference", frame)

			if cv2.waitKey(1) & 0xFF == ord("q"):
				break
	finally:
		cap.release()
		cv2.destroyAllWindows()


def main():
	args = get_args()
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	model = load_best_model(args, device)
	run_webcam_inference(model, args, device)


if __name__ == "__main__":
	main()
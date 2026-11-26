from typing import Dict, List, Any
import os
from .config import BOOKS_DIR


def get_registered_students() -> Dict[str, Dict[str, Any]]:
	"""Hardcoded registry for demo. Keys by username."""
	return {
		"alice": {
			"username": "alice",
			"password": "alice123",
			"id": "S1001",
			"name": "Alice Johnson",
			"stream": "Computer Science",
			"interests": ["AI", "Data Structures"],
		},
		"bob": {
			"username": "bob",
			"password": "bob123",
			"id": "S1002",
			"name": "Bob Smith",
			"stream": "Mechanical Engineering",
			"interests": ["Thermodynamics", "Materials"],
		},
	}


def get_suggested_books(stream: str) -> List[Dict[str, Any]]:
	"""Return simple suggestions mapping by stream and tags if files exist in books folder.
	Looks for PDFs; associates first few found as suggestions with naive tags.
	"""
	suggestions: List[Dict[str, Any]] = []
	if not os.path.isdir(BOOKS_DIR):
		return suggestions

	pdfs = []
	for root, _, files in os.walk(BOOKS_DIR):
		for f in files:
			if f.lower().endswith(".pdf"):
				pdfs.append(os.path.join(root, f))

	pdfs = sorted(pdfs)[:9]
	default_tags = {
		"Computer Science": ["Algorithms", "AI", "Systems"],
		"Mechanical Engineering": ["Mechanics", "Thermodynamics"],
	}
	tags = default_tags.get(stream, ["General"])

	for p in pdfs:
		suggestions.append({
			"title": os.path.splitext(os.path.basename(p))[0],
			"path": p,
			"tags": tags,
		})

	return suggestions



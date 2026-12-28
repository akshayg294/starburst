# Disclosures

## Outside data

- **Gaia DR3**, stars down to magnitude 12.5 north of declination 53°.
- **Hipparcos**, stars brighter than magnitude 7 that Gaia lacks, in the same area.

Both come from the public [Gaia archive](https://gea.esac.esa.int/archive/) of the European Space
Agency. They give the position and brightness of the stars, for the training labels and for the
scores. No other data was used besides the 30 frames of the assignment.

## Pretrained weights

None. Both networks were trained from scratch on the frames of the assignment.

## Open-source libraries

| Library | Used for |
|---|---|
| PyTorch | Networks and their training |
| NumPy, SciPy, OpenCV | Numbers, filters and fits |
| scikit-learn | Logistic regression for the confidences |
| Astropy | Reading FITS files |
| Polars | Tables |
| Pydantic, PyYAML | Settings |
| Matplotlib, Jupyter | Notebook |
| pytest, Ruff, uv | Tests, code style, installation |

The exact versions are in `uv.lock`. The label format is that of Ultralytics YOLO, but the library
itself is not used.

## AI-assisted tools

Claude Code (Anthropic) was used to help write the code. It was also used to build a tool that helped me look at image cut-outs of streak candidates to hand label.

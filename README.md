# Hader — attendance app for Windows

A Python desktop prototype I built to record attendance using face recognition. The aim is to develop it for university classes, with the app running on the instructor's laptop.

The app reads camera frames, compares detected faces with saved encodings and writes attendance records to an Excel file. It uses CustomTkinter for the interface, OpenCV for camera input and `face_recognition` for recognition.

## Demo

[Watch the project video](HaderVideo%20%282%29.mp4) · [YouTube demo](https://www.youtube.com/watch?v=qreqKrrbNwQ)

![Attendance app screenshot](Screenshot%202026-05-23%20222231.png)

## Files

- `app-final2.py` — desktop application.
- `requirements.txt` — Python dependencies from the development environment.
- `HaderVideo (2).mp4` — recorded demo.
- The PNG files show the application interface.

## Running the source

The dependency list includes Windows-specific packages. Use a separate Python environment on Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app-final2.py
```

Review the local camera and file paths in the script first. The application refers to local face encodings in `mecatronics_face_weights.pkl` and settings in `mecatronics_settings.json`; these are not included in this repository. Installing `dlib` may also require a compatible build environment.

This is a project prototype. I have not published an accuracy benchmark or validated it for unattended attendance decisions.

[More engineering projects](https://eslamnawar-portofoilio.vercel.app/)

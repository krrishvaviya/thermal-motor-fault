THERMAL MOTOR FAULT PROJECT - DATA FOLDER
Dataset: Induction Motor-Thermal Images (REVA University, Mendeley Data)
Link: https://data.mendeley.com/datasets/pymtdhfzbj/2

STEP 1  Open the link, click Download all files (a ZIP). Free, no code needed.
STEP 2  Put the ZIP inside the raw_download folder (do not unzip it).
STEP 3  Run the sorter on your laptop (needs Python):
          python organize_dataset.py
        OR in Google Colab: upload this whole folder to Drive, then run
          !python /content/drive/MyDrive/motor_project/organize_dataset.py
STEP 4  The script fills dataset/train, dataset/val, dataset/test with
        two classes: healthy and corroded (bearing fault).
        It prints the counts. Check that no number is 0.
STEP 5  Upload the motor_project folder to Google Drive and continue
        from Cell 4 of the Day 1 guide (skip Cells 2 and 3).

Class mapping (from the dataset's six states):
  healthy  = HFL, HML, HNL  (full / medium / no load)
  corroded = CFL, CML, CNL  (corroded bearing at the same loads)
If the script says some images are unknown, send me 5 file names and I will fix the rule.

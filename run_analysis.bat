@echo off
cd /d "c:\Users\Sandarbh Tjwari\Downloads"
echo Installing required packages...
pip install -r requirements.txt

echo.
echo Running crop recommendation analysis...
python crop_recommendation_analysis.py

echo.
echo Analysis complete! Press any key to exit.
pause

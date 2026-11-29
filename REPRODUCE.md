# Reproducing the analysis

The step folders are arranged for reviewing the results. The original scripts resolve imports and intermediate files through sibling stage folders. The supplied setup command restores that arrangement in a new directory and copies the analysis code there. You can open the submitted PNG and CSV files directly.

## Prepare a fresh project

From the extracted Submission folder, run the following in PowerShell. Choose a destination that does not already exist.

~~~powershell
python .\prepare_rerun.py ..\SpikeReplay
Set-Location ..\SpikeReplay
~~~

Place the course-provided raw_data folder in SpikeReplay. It must contain Set 7 and Set 8, each with chanMap.mat, stimuli.m and the original Spike Data directory (continuous channel files and all_channels.events). Use Python 3.10+ with NumPy, SciPy and Matplotlib 3.7+. Keep the original recording and channel filenames.

## Set 7

Run the lines in order from SpikeReplay. Each analysis writes its own timestamped Result folder. The next step reads generated data, including the machine-readable Step2_Input and Step3_Input handoffs.

~~~powershell
python Set7_Stage1/code/stage1.py
python Set7_Stage2/code/stage2.py
python Set7_Stage2/code/plot_step2_report.py
python Set7_Stage3/code/stage3.py
python Set7_Stage3/code/plot_stage3.py
python Set7_Stage4/code/stage4.py --plot
python Set7_Stage6/code/stage6.py
python Set7_Stage6/code/plot_stage6.py
python Set7_Stage7/code/plot_stage7.py
python Set7_Stage8/code/stage8.py
python Set7_Stage8/code/plot_stage8.py
python Set7_Summary/code/plot_set7_summary.py
~~~

## Set 8 and the comparison

From the same SpikeReplay directory, the existing driver runs the linked Set 8 stages and figures in order. To run one stage, replace all with its number or summary. The compare command reads the two completed recording analyses and produces the comparison figure and CSVs.

~~~powershell
python Set8/run_set8.py all
python Set8/run_set8.py compare
~~~

The packaged results were curated from existing full-array runs. Only the comparison and unit-figure index tables were assembled from those runs during packaging, along with the comparison figure. The original run metadata retains the original computer’s source paths. Fresh analysis runs record their own paths.

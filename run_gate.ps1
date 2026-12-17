Remove-Item results\fixed\gate_results.csv -ErrorAction SilentlyContinue
$csv = "results\fixed\pi_feeding_test_signal.csv"
python quality_gate.py $csv --clip pi_feeding_test --feed 670 --time-col time_s --signal-col diff_near --shift-col global_shift --video pi_feeding_test.mp4 --mad-scale 1.4826 --sharp-ref 66.78
python quality_gate.py $csv --clip pi_feeding_test_flow --feed 670 --time-col time_s --signal-col flow_near --shift-col global_shift --video pi_feeding_test.mp4 --mad-scale 1.4826 --sharp-ref 66.78

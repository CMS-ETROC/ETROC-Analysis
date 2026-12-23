# CERN SPS October 2025, CE telescope: which board each HV ladder moved (runs 12-20 and 25-31)

Raw data `/eos/uscms/store/user/lpcmtdstudies/CERN_tb_data_Oct2025_CE/run_<N>` (LPC EOS); board config
`../CERN_TB_2025Oct_CE.yaml`. Boards: 0 PT-NH39 (trig), 1 PT-NH42 (extra), 2 PT-NH41 (ref), 3 PT-NH47 (dut); "ET2.02
PacTech New HPK-N". Offset 20 everywhere. The run directories hold no run_metadata.yaml; there are READMEs only in run_12
("First hadrin bean in October 2025 / HV 220 for all sensors"), run_13 ("220 continuation of run_!2") and run_22
("Offset 6", not processed).

The log book has two HV ladders. In runs 14-20 board 3 (NH47) goes from 210 to 160 V; runs 25-31 follow the entry
"Beginning of HV scan for HV ch2", 220 to 160 V, entered in its HV3 "(Ch 2)" column, i.e. board 2 (NH41). The HV columns below are
the log book's. The data confirm the first ladder and put the second one on board 1 (NH42).

## Hit fraction and trigger

Hit fraction = share of triggers with a hit on the board, from 10 decoded files per run.

| run_key | run_dir | raw files | log-book HV b0/b1/b2/b3 | hit frac b0 | b1 | b2 | b3 | trigger (~100 %) |
|---|---|---|---|---|---|---|---|---|
| run12 | `run_12` | 100 | 220/220/220/220 | 0.994 | 0.891 | 0.853 | 0.845 | board 0 (= yaml trig) |
| run13 | `run_13` | 100 | 220/220/220/220 | 0.995 | 0.894 | 0.851 | 0.844 | board 0 (= yaml trig) |
| run14 | `run_14` | 112 | 220/220/220/210 | 0.995 | 0.895 | 0.857 | 0.853 | board 0 (= yaml trig) |
| run15 | `run_15` | 108 | 220/220/220/200 | 0.994 | 0.892 | 0.858 | 0.846 | board 0 (= yaml trig) |
| run16 | `run_16` | 127 | 220/220/220/190 | 0.995 | 0.898 | 0.859 | 0.845 | board 0 (= yaml trig) |
| run17 | `run_17` | 67 | 220/220/220/180 | 0.995 | 0.873 | 0.803 | 0.718 | board 0 (= yaml trig) |
| run18 | `run_18` | 112 | 220/220/220/180 | 0.995 | 0.896 | 0.864 | 0.822 | board 0 (= yaml trig) |
| run19 | `run_19` | 188 | 220/220/220/170 | 0.995 | 0.892 | 0.863 | 0.726 | board 0 (= yaml trig) |
| run20 | `run_20` | 122 | 220/220/220/160 | 0.995 | 0.895 | 0.867 | 0.687 | board 0 (= yaml trig) |
| run25 | `run_25` | 90 | 220/220/220/220 | 0.994 | 0.892 | 0.860 | 0.824 | board 0 (= yaml trig) |
| run26 | `run_26` | 150 | 220/220/210/220 | 0.992 | 0.885 | 0.863 | 0.828 | board 0 (= yaml trig) |
| run27 | `run_27` | 165 | 220/220/200/220 | 0.992 | 0.868 | 0.858 | 0.821 | board 0 (= yaml trig) |
| run28 | `run_28` | 65 | 220/220/190/220 | 0.993 | 0.838 | 0.859 | 0.826 | board 0 (= yaml trig) |
| run29 | `run_29` | 172 | 220/220/180/220 | 0.988 | 0.786 | 0.864 | 0.827 | board 0 (= yaml trig) |
| run30 | `run_30` | 73 | 220/220/170/220 | 0.993 | 0.741 | 0.864 | 0.834 | board 0 (= yaml trig) |
| run31 | `run_31` | 90 | 220/220/160/220 | 0.992 | 0.648 | 0.865 | 0.833 | board 0 (= yaml trig) |

## ToT and CAL

Median raw ToT and CAL codes per board, from the first raw file of each run.

| run_key | log-book HV b0/b1/b2/b3 | ToT b0 | b1 | b2 | b3 | CAL b0 | b1 | b2 | b3 |
|---|---|---|---|---|---|---|---|---|---|
| run12 | 220/220/220/220 | 94 | 86 | 84 | 86 | 149 | 149 | 146 | 144 |
| run13 | 220/220/220/220 | 91 | 84 | 84 | 86 | 150 | 149 | 146 | 144 |
| run14 | 220/220/220/210 | 90 | 82 | 82 | 79 | 150 | 150 | 147 | 144 |
| run15 | 220/220/220/200 | 88 | 82 | 81 | 73 | 150 | 150 | 147 | 145 |
| run16 | 220/220/220/190 | 89 | 82 | 81 | 68 | 150 | 150 | 146 | 144 |
| run17 | 220/220/220/180 | 89 | 84 | 83 | 65 | 147 | 146 | 145 | 143 |
| run18 | 220/220/220/180 | 92 | 87 | 86 | 68 | 151 | 150 | 146 | 145 |
| run19 | 220/220/220/170 | 90 | 85 | 85 | 62 | 151 | 150 | 146 | 145 |
| run20 | 220/220/220/160 | 90 | 84 | 83 | 57 | 151 | 149 | 146 | 144 |
| run25 | 220/220/220/220 | 90 | 86 | 86 | 88 | 150 | 150 | 147 | 144 |
| run26 | 220/220/210/220 | 90 | 80 | 85 | 87 | 149 | 150 | 146 | 144 |
| run27 | 220/220/200/220 | 89 | 73 | 84 | 85 | 150 | 150 | 147 | 144 |
| run28 | 220/220/190/220 | 88 | 68 | 84 | 85 | 150 | 150 | 146 | 143 |
| run29 | 220/220/180/220 | 88 | 62 | 84 | 85 | 150 | 150 | 147 | 144 |
| run30 | 220/220/170/220 | 89 | 58 | 83 | 84 | 150 | 150 | 147 | 144 |
| run31 | 220/220/160/220 | 92 | 57 | 85 | 87 | 151 | 151 | 148 | 146 |

## Result for runs 25-31

The ladder logged as "HV ch2" moves board 1 (PT-NH42), not board 2 (NH41):

- ToT: board 1 falls 86 -> 80 -> 73 -> 68 -> 62 -> 58 -> 57 codes over run25 ... run31 (logged 220 ... 160 V); board 2 stays at 83-86,
  boards 0 and 3 at 88-92 and 84-88, inside the 81-94 band the unscanned boards span in run12-run20, in all seven runs.
- Hit fraction: board 1 falls monotonically over all seven runs, 0.892 0.885 0.868 0.838 0.786 0.741 0.648 (run25 -> run31);
  board 2 stays 0.858-0.865. Board 3 in the control ladder also loses hit fraction
  at low HV (0.845 at 220 V, 0.687 at 160 V), though only below 190 V; the ToT is the cleaner signature.
- Positive control, run12-run20: board 3 (NH47) ToT 86 -> 57 codes for 220 -> 160 V, boards 0-2 flat.
- CAL: constant on every board in all 16 runs (within 3-5 codes; board 0 147-151, 1 146-151, 2 145-148, 3 143-146).

The yaml therefore enters runs 25-31 with the ladder on board 1 and board 2 at 220 V.

## Runs 32 and 36-38

Per-board hit fraction and median raw ToT over 10 decoded files spread over each run (all hits, no cuts). This is a
different sample from the ToT table above, so compare these four runs with each other. HV and offset are as entered in
the yaml: run32 has the "HV ch2" supply at 190 V on board 1 (as for runs 25-31) and offset 10 on board 2; runs 36-38 have
board 3 at 160 V with offsets 10/8/6, as logged.

| run_key | entered HV b0/b1/b2/b3 | offsets b0/b1/b2/b3 | hit frac b0 | b1 | b2 | b3 | ToT b0 | b1 | b2 | b3 |
|---|---|---|---|---|---|---|---|---|---|---|
| run32 | 220/190/220/220 | 20/20/10/20 | 0.993 | 0.860 | 0.861 | 0.834 | 93 | 73 | 124 | 89 |
| run36 | 220/220/220/160 | 20/20/20/10 | 0.994 | 0.879 | 0.845 | 0.793 | 66 | 88 | 87 | 124 |
| run37 | 220/220/220/160 | 20/20/20/8 | 0.940 | 0.818 | 0.804 | 0.342 | 59 | 86 | 73 | 56 |
| run38 | 220/220/220/160 | 20/20/20/6 | 0.717 | 0.760 | 0.805 | 0.682 | 56 | 75 | 71 | 58 |

Run32 matches what is entered: board 1 (190 V) is low in ToT and board 2 (offset 10) is high. Runs 36-38 do not match
the log:

- Board 0, logged at 220 V, falls to 66/59/56 codes against 93 in run32, the kind of drop a lower bias gives.
- Board 3, logged at 160 V, reads 124 codes in run36, the same as board 2 at 220 V with offset 10 in run32.
- In run38 the trigger board (board 0) has a hit in only 72 % of the triggers, fewer than boards 1 and 2.

The cause is not known (where the 160 V went, temperature, or something else). The yaml keeps the logged values and
marks runs 36-38 as not for bias studies.

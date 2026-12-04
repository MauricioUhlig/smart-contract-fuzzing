package main

import (
	"encoding/csv"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
)

// Generation represents a single fuzzing generation step.
type Generation struct {
	Generation         int     `json:"generation"`
	Time               float64 `json:"time"`
	TotalTransactions  int     `json:"total_transactions"`
	UniqueTransactions int     `json:"unique_transactions"`
	CodeCoverage       float64 `json:"code_coverage"`
	BranchCoverage     float64 `json:"branch_coverage"`
}

// Coverage is the final coverage summary emitted per contract (code coverage total = EVM instructions).
type Coverage struct {
	Percentage float64 `json:"percentage"`
	Covered    int     `json:"covered"`
	Total      int     `json:"total"`
}

// ContractData holds the data for a single contract inside a JSON file.
type ContractData struct {
	Generations        []Generation        `json:"generations"`
	CodeCoverage       *Coverage           `json:"code_coverage,omitempty"`
	SelectionDiversity *SelectionDiversity `json:"selection_diversity,omitempty"`
	ExecutionTime      float64             `json:"execution_time,omitempty"`
	MemoryConsumption  float64             `json:"memory_consumption,omitempty"`
	Seed               float64             `json:"seed,omitempty"`
	Tag                string              `json:"tag,omitempty"`
	Algorithm          string              `json:"algorithm,omitempty"`
}

// DiversityGeneration is the phenotypic-distance time recorded for one generation.
type DiversityGeneration struct {
	Generation  int     `json:"generation"`
	TimeElapsed float64 `json:"time_elapsed"`
	Time        float64 `json:"time"`
	Calls       int     `json:"calls"`
	Evaluations int     `json:"evaluations"`
}

// SelectionDiversity is the phenotypic-distance timing block emitted by the DivFuzz engine.
type SelectionDiversity struct {
	TotalTime float64               `json:"total_time"`
	Calls     int                   `json:"calls"`
	PerGen    []DiversityGeneration `json:"per_generation"`
}

// DiversityRecord is a per-generation diversity timing sample (one per run).
type DiversityRecord struct {
	Algorithm   string
	Contract    string
	Run         string
	Generation  int
	TimeElapsed float64
	Time        float64
}

// Record is a flattened row of data (one per generation).
type Record struct {
	Filename           string
	RelativePath       string
	Folder             string
	Contract           string
	Generation         int
	TimeElapsed        float64
	GenerationTime     float64
	TotalTransactions  int
	UniqueTransactions int
	CodeCoverage       float64
	BranchCoverage     float64
	TotalExecutionTime float64
	MemoryConsumption  float64
	Seed               float64
	Tag                string
	Algorithm          string
	TotalInstructions  int
}

// SmoothRecord includes a category field to distinguish global, small, and large.
type SmoothRecord struct {
	Algorithm    string
	TimeElapsed  float64
	CoverageType string // "code" or "branch"
	Category     string // "global", "small", "large"
	Mean         float64
	Std          float64
	Min          float64
	Max          float64
	SampleSize   int
}

func main() {
	// Command line arguments
	folderPath := flag.String("folder", "results", "Root folder containing JSON files")
	outputDir := flag.String("output", "conference_results_with_std", "Directory to write output files")
	timeInterval := flag.Float64("interval", 2.0, "Time interval for smoothing (seconds)")
	maxTime := flag.Float64("maxtime", 600.0, "Maximum time to consider (seconds)")
	threshold := flag.Int("threshold", 3632, "Instruction count threshold to separate small/large contracts")
	flag.Parse()

	// Ensure output directory exists
	if err := os.MkdirAll(*outputDir, 0755); err != nil {
		fmt.Fprintf(os.Stderr, "Error creating output directory: %v\n", err)
		os.Exit(1)
	}

	// Step 1: Find all JSON files recursively
	jsonFiles, err := findJSONFiles(*folderPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error walking directory: %v\n", err)
		os.Exit(1)
	}
	fmt.Printf("Found %d JSON files in %s\n", len(jsonFiles), *folderPath)

	// Step 2: Parse all JSON files and collect records
	records := []Record{}
	diversityRecords := []DiversityRecord{}
	for _, filePath := range jsonFiles {
		fileRecords, fileDiversity, err := parseJSONFile(filePath, *folderPath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error parsing %s: %v\n", filePath, err)
			continue
		}
		records = append(records, fileRecords...)
		diversityRecords = append(diversityRecords, fileDiversity...)
	}
	fmt.Printf("Parsed %d generation records and %d diversity records\n", len(records), len(diversityRecords))

	if len(records) == 0 && len(diversityRecords) == 0 {
		fmt.Println("No data found. Exiting.")
		return
	}

	// Step 3: Compute smoothed data for global, small, and large categories
	smoothRecords := computeSmoothedData(records, *timeInterval, *maxTime, *threshold)
	smoothRecords = append(smoothRecords, computeDiversitySmoothedData(diversityRecords, *timeInterval, *maxTime)...)

	// Step 4: Write the aggregated CSV
	aggCSVPath := filepath.Join(*outputDir, "aggregated_smooth_data.csv")
	if err := writeAggregatedCSV(aggCSVPath, smoothRecords); err != nil {
		fmt.Fprintf(os.Stderr, "Error writing aggregated CSV: %v\n", err)
		os.Exit(1)
	}
	fmt.Printf("Aggregated data written to %s\n", aggCSVPath)

	fmt.Println("Go processing completed.")
}

// findJSONFiles recursively returns a list of all .json files under root.
func findJSONFiles(root string) ([]string, error) {
	var files []string
	err := filepath.Walk(root, func(path string, info os.FileInfo, err error) error {
		if err != nil {
			return err
		}
		if !info.IsDir() && filepath.Ext(path) == ".json" {
			files = append(files, path)
		}
		return nil
	})
	return files, err
}

// parseJSONFile reads a JSON file, extracts all contracts, and returns generation and diversity records.
func parseJSONFile(filePath, rootFolder string) ([]Record, []DiversityRecord, error) {
	data, err := os.ReadFile(filePath)
	if err != nil {
		return nil, nil, err
	}

	var contracts map[string]ContractData
	if err := json.Unmarshal(data, &contracts); err != nil {
		return nil, nil, err
	}

	absPath, _ := filepath.Abs(filePath)
	absRoot, _ := filepath.Abs(rootFolder)
	relPath, _ := filepath.Rel(absRoot, absPath)
	folder := filepath.Dir(relPath)
	filename := filepath.Base(filePath)

	records := []Record{}
	diversityRecords := []DiversityRecord{}
	for contractName, contractData := range contracts {
		algorithm := contractData.Algorithm
		if algorithm == "" {
			algorithm = "unknown"
		}

		// The small/large split is by EVM instructions, not transaction count.
		totalInstructions := -1
		if contractData.CodeCoverage != nil {
			totalInstructions = contractData.CodeCoverage.Total
		} else {
			fmt.Fprintf(os.Stderr, "Warning: %s contract %s has no code_coverage.total; size will be uncategorized\n", filename, contractName)
		}

		// `generations[].time` is already cumulative since the run started, so use it
		// directly (don't accumulate again). GenerationTime is the per-generation delta.
		previousTime := 0.0
		for _, gen := range contractData.Generations {
			records = append(records, Record{
				Filename:           filename,
				RelativePath:       relPath,
				Folder:             folder,
				Contract:           contractName,
				Generation:         gen.Generation,
				TimeElapsed:        gen.Time,
				GenerationTime:     gen.Time - previousTime,
				TotalTransactions:  gen.TotalTransactions,
				UniqueTransactions: gen.UniqueTransactions,
				CodeCoverage:       gen.CodeCoverage,
				BranchCoverage:     gen.BranchCoverage,
				TotalExecutionTime: contractData.ExecutionTime,
				MemoryConsumption:  contractData.MemoryConsumption,
				Seed:               contractData.Seed,
				Tag:                contractData.Tag,
				Algorithm:          algorithm,
				TotalInstructions:  totalInstructions,
			})
			previousTime = gen.Time
		}

		if contractData.SelectionDiversity != nil {
			for _, dg := range contractData.SelectionDiversity.PerGen {
				diversityRecords = append(diversityRecords, DiversityRecord{
					Algorithm:   algorithm,
					Contract:    contractName,
					Run:         relPath,
					Generation:  dg.Generation,
					TimeElapsed: dg.TimeElapsed,
					Time:        dg.Time,
				})
			}
		}
	}
	return records, diversityRecords, nil
}

type stepEntry struct {
	time  float64
	value float64
}

// enforceNonDecreasing ensures values in step entries are non-decreasing over time.
// It modifies the slice in place.
func enforceNonDecreasing(entries []stepEntry) {
	if len(entries) == 0 {
		return
	}
	maxVal := entries[0].value
	for i := 1; i < len(entries); i++ {
		if entries[i].value < maxVal {
			entries[i].value = maxVal
		} else {
			maxVal = entries[i].value
		}
	}
}

// runKey identifies one execution of a contract. One JSON file == one run, so N
// repetitions of the same contract stay independent samples instead of being merged.
type runKey struct {
	contract string
	run      string
}

// computeSmoothedData builds aggregated time series for global, small, and large contracts.
// Coverage is made non-decreasing per run, then every time point is averaged over all runs
// (contract x repetition) so mean/std reflect run-to-run variability.
func computeSmoothedData(records []Record, interval, maxTime float64, threshold int) []SmoothRecord {
	// Group records by algorithm, contract and run.
	byAlgo := make(map[string]map[runKey][]Record)
	for _, r := range records {
		if byAlgo[r.Algorithm] == nil {
			byAlgo[r.Algorithm] = make(map[runKey][]Record)
		}
		k := runKey{contract: r.Contract, run: r.RelativePath}
		byAlgo[r.Algorithm][k] = append(byAlgo[r.Algorithm][k], r)
	}

	// Classify contract size per algorithm by EVM instruction count (code_coverage.total),
	// using the max over all its runs. 1=large, 0=small, -1=unknown (old JSON).
	contractSize := make(map[string]map[string]int) // algorithm -> contract -> classification
	for algo, runs := range byAlgo {
		contractSize[algo] = make(map[string]int)
		for k, recs := range runs {
			maxInstr := -1
			for _, r := range recs {
				if r.TotalInstructions > maxInstr {
					maxInstr = r.TotalInstructions
				}
			}
			cur, ok := contractSize[algo][k.contract]
			if !ok {
				cur = -1
				contractSize[algo][k.contract] = -1
			}
			if maxInstr < 0 {
				continue
			}
			if maxInstr > threshold {
				contractSize[algo][k.contract] = 1
			} else if cur == -1 {
				contractSize[algo][k.contract] = 0
			}
		}
	}

	timePoints := make([]float64, 0)
	for t := 0.0; t <= maxTime+1e-9; t += interval {
		timePoints = append(timePoints, t)
	}

	smoothRecords := []SmoothRecord{}

	// For each algorithm
	for algo, runs := range byAlgo {
		// Build one step function per run (code and branch)
		codeSteps := make(map[runKey][]stepEntry)
		branchSteps := make(map[runKey][]stepEntry)

		for k, recs := range runs {
			// Sort records by time
			sort.Slice(recs, func(i, j int) bool {
				return recs[i].TimeElapsed < recs[j].TimeElapsed
			})
			code := make([]stepEntry, 0, len(recs))
			branch := make([]stepEntry, 0, len(recs))
			for _, r := range recs {
				code = append(code, stepEntry{time: r.TimeElapsed, value: r.CodeCoverage})
				branch = append(branch, stepEntry{time: r.TimeElapsed, value: r.BranchCoverage})
			}
			// Enforce monotonicity per run
			enforceNonDecreasing(code)
			enforceNonDecreasing(branch)

			codeSteps[k] = code
			branchSteps[k] = branch
		}

		// For each coverage type
		for _, coverageType := range []string{"code", "branch"} {
			var steps map[runKey][]stepEntry
			if coverageType == "code" {
				steps = codeSteps
			} else {
				steps = branchSteps
			}

			// For each time point
			for _, tp := range timePoints {
				// Collect one value per (contract, run) sample
				globalVals := []float64{}
				smallVals := []float64{}
				largeVals := []float64{}

				for k, step := range steps {
					// Binary search for latest value at or before tp
					idx := sort.Search(len(step), func(i int) bool {
						return step[i].time > tp
					})
					if idx > 0 {
						val := step[idx-1].value
						globalVals = append(globalVals, val)
						switch contractSize[algo][k.contract] {
						case 1:
							largeVals = append(largeVals, val)
						case 0:
							smallVals = append(smallVals, val)
						}
					}
				}

				// Helper to add a record
				addRecord := func(category string, vals []float64) {
					if len(vals) == 0 {
						return
					}
					mean, std, minVal, maxVal := stats(vals)
					smoothRecords = append(smoothRecords, SmoothRecord{
						Algorithm:    algo,
						TimeElapsed:  tp,
						CoverageType: coverageType,
						Category:     category,
						Mean:         mean,
						Std:          std,
						Min:          minVal,
						Max:          maxVal,
						SampleSize:   len(vals),
					})
				}

				addRecord("global", globalVals)
				addRecord("small", smallVals)
				addRecord("large", largeVals)
			}
		}
	}

	return smoothRecords
}

// computeDiversitySmoothedData builds time-indexed series for the time spent on the
// phenotypic-distance selection fallback. Two series are emitted:
//   - diversity_cumulative: cumulative seconds spent computing the distance
//   - diversity_share: cumulative distance time as a percentage of elapsed time
//
// Each run is turned into a step function and sampled at the same time points as coverage,
// then averaged across runs so mean/std reflect run-to-run variability.
func computeDiversitySmoothedData(records []DiversityRecord, interval, maxTime float64) []SmoothRecord {
	if len(records) == 0 {
		return nil
	}

	timePoints := make([]float64, 0)
	for t := 0.0; t <= maxTime+1e-9; t += interval {
		timePoints = append(timePoints, t)
	}

	// Group per (algorithm, contract, run).
	byAlgo := make(map[string]map[runKey][]DiversityRecord)
	for _, r := range records {
		if byAlgo[r.Algorithm] == nil {
			byAlgo[r.Algorithm] = make(map[runKey][]DiversityRecord)
		}
		k := runKey{contract: r.Contract, run: r.Run}
		byAlgo[r.Algorithm][k] = append(byAlgo[r.Algorithm][k], r)
	}

	smoothRecords := []SmoothRecord{}

	for algo, runs := range byAlgo {
		cumSteps := make(map[runKey][]stepEntry)
		shareSteps := make(map[runKey][]stepEntry)

		for k, recs := range runs {
			sort.Slice(recs, func(i, j int) bool {
				return recs[i].TimeElapsed < recs[j].TimeElapsed
			})
			cum := make([]stepEntry, 0, len(recs))
			share := make([]stepEntry, 0, len(recs))
			total := 0.0
			for _, r := range recs {
				total += r.Time
				cum = append(cum, stepEntry{time: r.TimeElapsed, value: total})
				if r.TimeElapsed > 0 {
					share = append(share, stepEntry{time: r.TimeElapsed, value: total / r.TimeElapsed * 100.0})
				}
			}
			cumSteps[k] = cum
			shareSteps[k] = share
		}

		for _, coverageType := range []string{"diversity_cumulative", "diversity_share"} {
			var steps map[runKey][]stepEntry
			if coverageType == "diversity_cumulative" {
				steps = cumSteps
			} else {
				steps = shareSteps
			}

			for _, tp := range timePoints {
				vals := []float64{}
				for _, step := range steps {
					idx := sort.Search(len(step), func(i int) bool {
						return step[i].time > tp
					})
					if idx > 0 {
						vals = append(vals, step[idx-1].value)
					}
				}
				if len(vals) == 0 {
					continue
				}

				mean, std, minVal, maxVal := stats(vals)
				smoothRecords = append(smoothRecords, SmoothRecord{
					Algorithm:    algo,
					TimeElapsed:  tp,
					CoverageType: coverageType,
					Category:     "global",
					Mean:         mean,
					Std:          std,
					Min:          minVal,
					Max:          maxVal,
					SampleSize:   len(vals),
				})
			}
		}
	}

	return smoothRecords
}

// stats returns mean, standard deviation, min, max of a slice of float64.
func stats(vals []float64) (mean, std, minVal, maxVal float64) {
	if len(vals) == 0 {
		return 0, 0, 0, 0
	}
	minVal = vals[0]
	maxVal = vals[0]
	sum := 0.0
	for _, v := range vals {
		sum += v
		if v < minVal {
			minVal = v
		}
		if v > maxVal {
			maxVal = v
		}
	}
	mean = sum / float64(len(vals))

	// Standard deviation
	var sumSq float64
	for _, v := range vals {
		diff := v - mean
		sumSq += diff * diff
	}
	std = math.Sqrt(sumSq / float64(len(vals)))
	return
}

// writeAggregatedCSV writes the smoothed records to a single CSV.
func writeAggregatedCSV(filename string, records []SmoothRecord) error {
	file, err := os.Create(filename)
	if err != nil {
		return err
	}
	defer file.Close()

	writer := csv.NewWriter(file)
	defer writer.Flush()

	header := []string{"algorithm", "time_elapsed", "coverage_type", "category", "mean", "std", "min", "max", "sample_size"}
	if err := writer.Write(header); err != nil {
		return err
	}

	for _, r := range records {
		row := []string{
			r.Algorithm,
			strconv.FormatFloat(r.TimeElapsed, 'f', -1, 64),
			r.CoverageType,
			r.Category,
			strconv.FormatFloat(r.Mean, 'f', -1, 64),
			strconv.FormatFloat(r.Std, 'f', -1, 64),
			strconv.FormatFloat(r.Min, 'f', -1, 64),
			strconv.FormatFloat(r.Max, 'f', -1, 64),
			strconv.Itoa(r.SampleSize),
		}
		if err := writer.Write(row); err != nil {
			return err
		}
	}
	return nil
}

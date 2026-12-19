#!/usr/bin/env fish
# Run from any directory. Keep the caller's Python and thinking settings intact.
cd (dirname (status filename))/..; or exit 2
set -l python ./test_venv/bin/python
set -lx FRIDAY_THINKING 0
set -l suites context runtime model planner specialists
if test (count $argv) -gt 0
    for name in $argv
        if not contains -- $name $suites
            echo "Choose from $suites" >&2
            exit 2
        end
    end
    set suites $argv
end
set -l out benchmark_results/(date +%Y%m%d-%H%M%S)-$fish_pid
mkdir -p $out; or exit 2
echo "Saving results in $PWD/$out"
set -l result 0
for name in $suites
    set -l args
    switch $name
        case context
            set args scripts/benchmark_modes.py --backend context --repeat 1000
        case runtime
            set args scripts/benchmark_modes.py --backend replay --repeat 100
        case model
            set args scripts/benchmark_modes.py --backend model --repeat 3 --threads 4
        case planner
            set args scripts/benchmark_planner.py --suite compact
        case specialists
            set args scripts/benchmark_planner.py --suite roles
    end
    echo "Running $name"
    $python $args --json $out/$name.json
    set -l code $status
    if test $code -ne 0
        if test $code -eq 1; and test -s $out/$name.json
            echo "$name had scoring misses. See $out/$name.json" >&2
            if test $result -eq 0
                set result 1
            end
        else
            echo "$name failed to run (exit $code)" >&2
            set result 2
        end
    end
end
exit $result

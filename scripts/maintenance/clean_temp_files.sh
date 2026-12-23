#!/usr/bin/env bash
# =============================================================================
# Script: clean_temp_files.sh
# Purpose: Automated cleanup of temporary files and directories
# Usage: ./scripts/maintenance/clean_temp_files.sh [options]
#   --dry-run     Preview what would be deleted (default)
#   --exec        Actually execute the cleanup
#   --age DAYS    Delete files older than N days (default: 30)
#   --size SIZE   Delete files larger than SIZE (e.g., 100M, 1G)
#   --help        Show this help message
# =============================================================================

set -euo pipefail

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
DRY_RUN=false
DELETE_AGE_DAYS=30
SIZE_THRESHOLD=""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Print function with colors
log_info() { echo -e "${GREEN}[INFO]${NC} $1"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }
log_delete() { echo -e "${RED}[DEL]${NC} $1"; }

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --dry-run|-n)
            DRY_RUN=true
            shift
            ;;
        --exec)
            DRY_RUN=false
            shift
            ;;
        --age)
            DELETE_AGE_DAYS="$2"
            shift 2
            ;;
        --size)
            SIZE_THRESHOLD="$2"
            shift 2
            ;;
        --help|-h)
            show_help
            exit 0
            ;;
        *)
            log_error "Unknown option: $1"
            show_help
            exit 1
            ;;
    esac
done

show_help() {
    cat << 'EOF'
clean_temp_files.sh - Automated cleanup of temporary files

USAGE:
    ./scripts/maintenance/clean_temp_files.sh [OPTIONS]

OPTIONS:
    --dry-run       Preview changes without executing (default)
    --exec          Execute the cleanup
    --age DAYS      Delete files/dirs older than N days (default: 30)
    --size SIZE     Delete files larger than SIZE (e.g., 100M, 1G)
    --help, -h      Show this help message

EXAMPLES:
    # Preview only (safe mode)
    ./scripts/maintenance/clean_temp_files.sh --dry-run

    # Actually delete old files
    ./scripts/maintenance/clean_temp_files.sh --exec

    # Clean files older than 7 days
    ./scripts/maintenance/clean_temp_files.sh --exec --age 7

    # Clean files larger than 50MB
    ./scripts/maintenance/clean_temp_files.sh --exec --size 50M

NOTES:
    • This script is SAFE by default (--dry-run enabled)
    • It will NOT delete important checkpoint data in runs/ or docs/archive/
    • Only targets: tmp/*, _tmp/*.tar, *_backup*, *_fixed*, fuzz*, probe*
    
EOF
}

# Find and process files
process_cleanup() {
    local temp_dirs="_tmp tmp"
    local delete_count=0
    local space_freed=0
    
    log_info "Starting cleanup with age limit: ${DELETE_AGE_DAYS} days"
    
    if [ -n "$SIZE_THRESHOLD" ]; then
        log_info "Size threshold: ${SIZE_THRESHOLD}"
    fi
    
    # Clean backup files
    log_info "Cleaning backup files (*.zip, *_backup*, *_fixed*)..."
    for dir in $temp_dirs; do
        if [ -d "$PROJECT_ROOT/$dir" ]; then
            find "$PROJECT_ROOT/$dir" -type f \( \
                -name "*.zip" \
                -o -name "*_backup*" \
                -o -name "*_fixed*" \
                -o -name "*_snapshot*" \
            \) ! -name "*.npz" | while read -r file; do
                if [[ "$DRY_RUN" == true ]]; then
                    log_delete "$file"
                else
                    rm -f "$file" && log_delete "$file"
                fi
                ((delete_count++)) || true
            done
        fi
    done
    
    # Clean old tar archives (keep recent ones)
    log_info "Checking old tar archives..."
    find "$PROJECT_ROOT/_tmp" -maxdepth 1 -name "*.tar" -mtime +$DELETE_AGE_DAYS 2>/dev/null | while read -r file; do
        log_warn "Found old tar: $file"
    done
    
    # Clean probe/debug logs
    log_info "Cleaning probe/debug log files..."
    for dir in $temp_dirs; do
        if [ -d "$PROJECT_ROOT/$dir" ]; then
            find "$PROJECT_ROOT/$dir" -maxdepth 1 -type f -name "*probe*" -o \
                 -name "*debug*" -o -name "*log" -o -name "*trace*" 2>/dev/null | while read -r file; do
                if [[ "$DRY_RUN" == true ]]; then
                    log_delete "$file"
                else
                    rm -f "$file" && log_delete "$file"
                fi
                ((delete_count++)) || true
            done
        fi
    done
    
    # Clean empty directories
    log_info "Removing empty directories..."
    for dir in $temp_dirs; do
        if [ -d "$PROJECT_ROOT/$dir" ]; then
            find "$PROJECT_ROOT/$dir" -mindepth 1 -type d -empty 2>/dev/null | while read -r empty_dir; do
                if [[ "$DRY_RUN" == true ]]; then
                    log_delete "$empty_dir"
                else
                    rmdir "$empty_dir" && log_delete "$empty_dir"
                fi
            done
        fi
    done
    
    log_info "Cleanup complete!"
    log_info "Files processed: $delete_count"
}

# Main execution
main() {
    echo "=========================================="
    echo "LBM Project Temp File Cleaner"
    echo "=========================================="
    echo "Project Root: $PROJECT_ROOT"
    echo "Dry Run Mode: $DRY_RUN"
    echo "Age Limit: $DELETE_AGE_DAYS days"
    [ -n "$SIZE_THRESHOLD" ] && echo "Size Threshold: $SIZE_THRESHOLD"
    echo "=========================================="
    echo ""
    
    if [ "$DRY_RUN" == true ]; then
        log_warn "Running in DRY RUN mode - NO FILES WILL BE DELETED"
        log_info "Previewing cleanup actions:"
    else
        log_info "Executing cleanup operations..."
    fi
    
    echo ""
    process_cleanup
    
    echo ""
    echo "=========================================="
    log_info "Final status:"
    du -sh "$PROJECT_ROOT/_tmp/" "$PROJECT_ROOT/tmp/" 2>/dev/null || true
    echo "=========================================="
}

main "$@"

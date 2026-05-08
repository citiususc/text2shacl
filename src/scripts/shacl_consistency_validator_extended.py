"""
SHACL Consistency Validator - Extended Version

This script validates consistency between two SHACL shape graphs by comparing:
1. Target Class Inconsistency (TCI): Different target classes across shapes
2. Property Path Inconsistency (PPI): Different property paths for shared classes
3. Value Constraint Inconsistency (VCI): Different constraint values for shared (class, property) pairs

Extended to support all SHACL Core constraints with direct comparability.
"""

import argparse
import sys
import json
from rdflib import Graph, URIRef, RDF, Namespace
from collections import defaultdict
from typing import Dict, List, Tuple, Set, Any, Optional
from rdflib.namespace import OWL, RDF, RDFS, SH, XSD


# Supported constraints that can be directly compared
SUPPORTED_VALUE_CONSTRAINTS = {
    SH.datatype,
    SH['class'],
    SH.nodeKind,
}

SUPPORTED_CARDINALITY_CONSTRAINTS = {
    SH.minCount,
    SH.maxCount,
}

SUPPORTED_STRING_CONSTRAINTS = {
    SH.minLength,
    SH.maxLength,
    SH.pattern,
    SH.languageIn,
    SH.uniqueLang,
}

SUPPORTED_NUMERIC_CONSTRAINTS = {
    SH.minInclusive,
    SH.maxInclusive,
    SH.minExclusive,
    SH.maxExclusive,
}

SUPPORTED_VALUE_RANGE_CONSTRAINTS = {
    SH['in'],
    SH.hasValue,
}

SUPPORTED_PROPERTY_PAIR_CONSTRAINTS = {
    SH.equals,
    SH.disjoint,
    SH.lessThan,
    SH.lessThanOrEquals,
}

SUPPORTED_OTHER_CONSTRAINTS = {
    SH.closed,
    SH.ignoredProperties,
}

# Logical constraints that need structural comparison (one level deep)
LOGICAL_CONSTRAINTS = {
    SH['or'],
    SH['and'],
    SH.xone,
    SH['not'],
}

# All supported constraints
ALL_SUPPORTED_CONSTRAINTS = (
    SUPPORTED_VALUE_CONSTRAINTS |
    SUPPORTED_CARDINALITY_CONSTRAINTS |
    SUPPORTED_STRING_CONSTRAINTS |
    SUPPORTED_NUMERIC_CONSTRAINTS |
    SUPPORTED_VALUE_RANGE_CONSTRAINTS |
    SUPPORTED_PROPERTY_PAIR_CONSTRAINTS |
    SUPPORTED_OTHER_CONSTRAINTS |
    LOGICAL_CONSTRAINTS
)

# Unsupported constraints (require semantic comparison or recursion)
UNSUPPORTED_CONSTRAINTS = {
    SH.node: "Node shape references require recursive comparison",
    SH.property: "Nested property shapes require recursive comparison",
    SH.sparql: "SPARQL-based constraints require semantic equivalence checking",
    SH.qualifiedValueShape: "Qualified value shapes require recursive comparison",
    SH.qualifiedMinCount: "Qualified constraints require recursive comparison",
    SH.qualifiedMaxCount: "Qualified constraints require recursive comparison",
    # SH.js would be here if using SHACL-JS extension
}


# ============================================================================
# Utility Functions
# ============================================================================

def parse_rdf_list(graph: Graph, head: URIRef) -> List[Any]:
    """
    Parse an RDF collection (e.g., sh:or, sh:and, sh:in lists).
    
    Args:
        graph: RDF graph
        head: Head of the RDF list
        
    Returns:
        List of items in the RDF collection
    """
    items = []
    current = head
    while current and current != RDF.nil:
        first = graph.value(current, RDF.first)
        if first:
            items.append(first)
        current = graph.value(current, RDF.rest)
    return items


def is_supported_constraint(constraint_type: URIRef) -> bool:
    """
    Check if a constraint type is supported for comparison.
    
    Args:
        constraint_type: SHACL constraint predicate
        
    Returns:
        True if the constraint can be compared, False otherwise
    """
    return constraint_type in ALL_SUPPORTED_CONSTRAINTS


def extract_simple_constraint_value(graph: Graph, shape: URIRef, constraint_type: URIRef) -> Optional[Any]:
    """
    Extract a simple constraint value from a shape.
    
    Args:
        graph: RDF graph
        shape: Shape node
        constraint_type: Type of constraint (e.g., sh:datatype, sh:minCount)
        
    Returns:
        Constraint value or None if not present
    """
    value = graph.value(shape, constraint_type)
    if value is None:
        return None
    
    # For sh:in and sh:ignoredProperties, parse the RDF list
    if constraint_type in {SH['in'], SH.ignoredProperties}:
        if value:
            return frozenset(str(item) for item in parse_rdf_list(graph, value))
        return None
    
    # For sh:languageIn, parse the language tag list
    if constraint_type == SH.languageIn:
        if value:
            return frozenset(str(item) for item in parse_rdf_list(graph, value))
        return None
    
    # For most constraints, return string representation
    return str(value)


def extract_logical_constraint(graph: Graph, shape: URIRef, constraint_type: URIRef) -> Optional[frozenset]:
    """
    Extract a logical constraint (sh:or, sh:and, sh:xone, sh:not) from a shape.
    Only goes one level deep. If sh:node is encountered, only compares URI reference.
    
    Args:
        graph: RDF graph
        shape: Shape node
        constraint_type: Logical constraint type (sh:or, sh:and, etc.)
        
    Returns:
        Frozenset of constraint dictionaries or None if not present
    """
    logical_node = graph.value(shape, constraint_type)
    if not logical_node:
        return None
    
    # For sh:not, there's no list
    if constraint_type == SH['not']:
        inner_constraints = extract_all_constraints_from_shape(graph, logical_node, depth=0)
        # Convert dict to frozenset of items for hashability
        return frozenset([(k, _freeze_value(v)) for k, v in inner_constraints.items()])
    
    # For sh:or, sh:and, sh:xone, parse the list
    alternatives = parse_rdf_list(graph, logical_node)
    result = []
    
    for alt_shape in alternatives:
        inner_constraints = extract_all_constraints_from_shape(graph, alt_shape, depth=0)
        # Convert dict to frozenset of items for hashability
        result.append(frozenset([(k, _freeze_value(v)) for k, v in inner_constraints.items()]))
    
    return frozenset(result)


def _freeze_value(value: Any) -> Any:
    """Convert a value to a hashable/frozen format."""
    if isinstance(value, set):
        return frozenset(value)
    elif isinstance(value, dict):
        return frozenset([(k, _freeze_value(v)) for k, v in value.items()])
    elif isinstance(value, list):
        return tuple(_freeze_value(v) for v in value)
    return value


def extract_all_constraints_from_shape(graph: Graph, shape: URIRef, depth: int = 1) -> Dict[URIRef, Any]:
    """
    Extract all constraints from a shape node.
    
    Args:
        graph: RDF graph
        shape: Shape node (can be NodeShape or PropertyShape)
        depth: Recursion depth for logical constraints (0 = don't recurse into logical constraints)
        
    Returns:
        Dictionary mapping constraint types to their values
    """
    constraints = {}
    
    # Extract simple constraints
    for constraint_type in (SUPPORTED_VALUE_CONSTRAINTS | 
                           SUPPORTED_CARDINALITY_CONSTRAINTS |
                           SUPPORTED_STRING_CONSTRAINTS |
                           SUPPORTED_NUMERIC_CONSTRAINTS |
                           SUPPORTED_VALUE_RANGE_CONSTRAINTS |
                           SUPPORTED_PROPERTY_PAIR_CONSTRAINTS |
                           SUPPORTED_OTHER_CONSTRAINTS):
        value = extract_simple_constraint_value(graph, shape, constraint_type)
        if value is not None:
            constraints[constraint_type] = value
    
    # Extract logical constraints (only if depth > 0)
    if depth > 0:
        for constraint_type in LOGICAL_CONSTRAINTS:
            value = extract_logical_constraint(graph, shape, constraint_type)
            if value is not None:
                constraints[constraint_type] = value
    
    # Check for sh:node (unsupported, but we record it)
    node_ref = graph.value(shape, SH.node)
    if node_ref:
        constraints[SH.node] = str(node_ref)
    
    # Check for sh:class as alternative to node
    if SH['class'] not in constraints:
        class_ref = graph.value(shape, SH['class'])
        if class_ref:
            constraints[SH['class']] = str(class_ref)
    
    return constraints


def extract_constraints_for_class_path(graph: Graph, target_class: URIRef, path: URIRef) -> Dict[URIRef, Set]:
    """
    Extract all constraints for a given (targetClass, path) pair.
    Handles sh:or at the property level.
    
    Args:
        graph: RDF graph
        target_class: Target class
        path: Property path
        
    Returns:
        Dictionary mapping constraint types to sets of values
    """
    # Find all shapes targeting this class
    shape_list = []
    for ns, _, cls in graph.triples((None, SH.targetClass, target_class)):
        # Direct property shapes
        for ps in graph.objects(ns, SH.property):
            ps_path = graph.value(ps, SH.path)
            if ps_path == path:
                shape_list.append(ps)
        
        # Property path directly on node shape
        ns_path = graph.value(ns, SH.path)
        if ns_path == path:
            shape_list.append(ns)
        
        # sh:or at node level containing property shapes
        or_node = graph.value(ns, SH['or'])
        if or_node:
            for or_item in parse_rdf_list(graph, or_node):
                for ps in graph.objects(or_item, SH.property):
                    ps_path = graph.value(ps, SH.path)
                    if ps_path == path:
                        shape_list.append(ps)
    
    # Aggregate all constraints
    constraint_map = defaultdict(set)
    
    for shape in shape_list:
        constraints = extract_all_constraints_from_shape(graph, shape, depth=1)
        for constraint_type, value in constraints.items():
            # Handle different value types
            if isinstance(value, (frozenset, set)):
                constraint_map[constraint_type].add(value)
            else:
                constraint_map[constraint_type].add(value)
        
        # Handle sh:or at property shape level
        or_node = graph.value(shape, SH['or'])
        if or_node:
            for alt in parse_rdf_list(graph, or_node):
                alt_constraints = extract_all_constraints_from_shape(graph, alt, depth=0)
                for constraint_type, value in alt_constraints.items():
                    if isinstance(value, (frozenset, set)):
                        constraint_map[constraint_type].add(value)
                    else:
                        constraint_map[constraint_type].add(value)
    
    # Handle nodeKind expansion
    if SH.nodeKind in constraint_map:
        expanded = set()
        for k in constraint_map[SH.nodeKind]:
            expanded.add(k)
            # Expand composite nodeKinds
            if k == str(SH.IRIOrLiteral):
                expanded.add(str(SH.IRI))
                expanded.add(str(SH.Literal))
            elif k == str(SH.BlankNodeOrIRI):
                expanded.add(str(SH.IRI))
                expanded.add(str(SH.BlankNode))
            elif k == str(SH.BlankNodeOrLiteral):
                expanded.add(str(SH.Literal))
                expanded.add(str(SH.BlankNode))
        constraint_map[SH.nodeKind] = expanded
    
    return dict(constraint_map)


# ============================================================================
# Main Validator Class
# ============================================================================

class SHACLConsistencyValidator:
    """
    Validates consistency between multiple SHACL shape graphs.
    Supports all SHACL Core constraints with direct comparability.
    """
    
    def __init__(self):
        self.sources = {}  # {source_name: Graph}
        self.source_target_classes = {}  # {source: set of target classes}
        self.source_class_properties = {}  # {source: {class: set(properties)}}
        self.source_constraints = {}  # {source: {(class, prop): {constraint_type: set(values)}}}
    
    
    def extract_all_shapes(self):
        """Extract target classes, property paths, and constraints from all sources."""
        for source_name, g in self.sources.items():
            target_classes = set()
            class_properties = defaultdict(set)
            
            # Extract target classes and their properties
            for ns, _, cls in g.triples((None, SH.targetClass, None)):
                target_classes.add(cls)
                
                # Direct property shapes
                for ps in g.objects(ns, SH.property):
                    path = g.value(ps, SH.path)
                    if path:
                        class_properties[cls].add(path)
                
                # Path directly on node shape
                path = g.value(ns, SH.path)
                if path:
                    class_properties[cls].add(path)
                
                # sh:or at node level
                or_node = g.value(ns, SH['or'])
                if or_node:
                    for or_item in parse_rdf_list(g, or_node):
                        for ps in g.objects(or_item, SH.property):
                            path = g.value(ps, SH.path)
                            if path:
                                class_properties[cls].add(path)
            
            self.source_target_classes[source_name] = target_classes
            self.source_class_properties[source_name] = dict(class_properties)
            
            # Extract constraints for each (class, property) pair
            self.source_constraints[source_name] = {}
            for cls in target_classes:
                for prop in class_properties.get(cls, set()):
                    constraints = extract_constraints_for_class_path(g, cls, prop)
                    if constraints:
                        self.source_constraints[source_name][(cls, prop)] = constraints
    
    
    def check_target_class_inconsistency(self) -> Optional[Dict]:
        """
        Detect Target Class Inconsistency (TCI) across all sources.
        
        Returns:
            Report dict or None if no inconsistencies found
        """
        all_sources = list(self.source_target_classes.keys())
        
        # Find classes that appear in some sources but not all
        all_classes = set()
        for classes in self.source_target_classes.values():
            all_classes.update(classes)
        
        diff_classes = set()
        for cls in all_classes:
            sources_with_class = {src for src, classes in self.source_target_classes.items() if cls in classes}
            if len(sources_with_class) != len(all_sources):
                diff_classes.add(cls)
        
        if not diff_classes:
            return None
        
        result = {
            "type": "TCI",
            "description": "Target Class Inconsistency",
            "inconsistencies": []
        }
        
        for cls in sorted(diff_classes, key=str):
            entry = {
                "targetClass": str(cls),
                "presentIn": [],
                "missingIn": []
            }
            for src in all_sources:
                if cls in self.source_target_classes.get(src, set()):
                    entry["presentIn"].append(src)
                else:
                    entry["missingIn"].append(src)
            result["inconsistencies"].append(entry)
        
        return result
    
    
    def check_property_path_inconsistency(self) -> Optional[Dict]:
        """
        Detect Property Path Inconsistency (PPI) across shared target classes.
        
        Returns:
            Report dict or None if no inconsistencies found
        """
        all_sources = list(self.source_class_properties.keys())
        
        # Find shared target classes
        shared_classes = set.intersection(*[
            set(cp.keys()) for cp in self.source_class_properties.values() if cp
        ])
        
        diff_pairs = set()
        
        for cls in shared_classes:
            # Get all properties for this class across all sources
            all_props = set()
            for src in all_sources:
                all_props.update(self.source_class_properties[src].get(cls, set()))
            
            # Check which properties are not in all sources
            for prop in all_props:
                sources_with_prop = {
                    src for src in all_sources 
                    if prop in self.source_class_properties[src].get(cls, set())
                }
                if len(sources_with_prop) != len(all_sources):
                    diff_pairs.add((cls, prop))
        
        if not diff_pairs:
            return None
        
        result = {
            "type": "PPI",
            "description": "Property Path Inconsistency",
            "inconsistencies": []
        }
        
        for cls, prop in sorted(diff_pairs, key=lambda x: (str(x[0]), str(x[1]))):
            entry = {
                "targetClass": str(cls),
                "propertyPath": str(prop),
                "presentIn": [],
                "missingIn": []
            }
            for src in all_sources:
                if prop in self.source_class_properties.get(src, {}).get(cls, set()):
                    entry["presentIn"].append(src)
                else:
                    entry["missingIn"].append(src)
            result["inconsistencies"].append(entry)
        
        return result
    
    
    def check_constraint_inconsistency(self) -> Optional[Dict]:
        """
        Detect Value Constraint Inconsistency (VCI) across shared (class, property) pairs.
        Also reports unsupported constraints.
        
        Returns:
            Report dict with inconsistencies and unsupported constraints, or None if nothing found
        """
        all_sources = list(self.source_constraints.keys())
        
        # Find shared (class, property) pairs
        shared_pairs = set.intersection(*[
            set(constraints.keys()) for constraints in self.source_constraints.values()
        ])
        
        inconsistencies = []
        unsupported = []
        
        for cls, prop in sorted(shared_pairs, key=lambda x: (str(x[0]), str(x[1]))):
            # Collect all constraint types and values across sources
            constraint_presence = defaultdict(lambda: defaultdict(set))
            
            for src in all_sources:
                constraint_dict = self.source_constraints[src].get((cls, prop), {})
                
                for constraint_type, value_set in constraint_dict.items():
                    # Check if this constraint is unsupported
                    if constraint_type in UNSUPPORTED_CONSTRAINTS:
                        for value in value_set:
                            unsupported.append({
                                "targetClass": str(cls),
                                "propertyPath": str(prop),
                                "constraintType": str(constraint_type),
                                "value": str(value),
                                "reason": UNSUPPORTED_CONSTRAINTS[constraint_type],
                                "source": src
                            })
                        continue
                    
                    # Record which sources have which values for this constraint
                    for value in value_set:
                        constraint_presence[constraint_type][value].add(src)
            
            # Check for inconsistencies
            for constraint_type, value_map in constraint_presence.items():
                for value, sources_with_value in value_map.items():
                    if len(sources_with_value) != len(all_sources):
                        presentIn = list(sources_with_value)
                        missingIn = list(set(all_sources) - sources_with_value)
                        
                        # Format the value for output
                        if isinstance(value, frozenset):
                            value_str = sorted([str(v) for v in value])
                        else:
                            value_str = str(value)
                        
                        inconsistencies.append({
                            "targetClass": str(cls),
                            "propertyPath": str(prop),
                            "constraint": [str(constraint_type), value_str],
                            "presentIn": presentIn,
                            "missingIn": missingIn
                        })
        
        # Return report if there are any inconsistencies or unsupported constraints
        if not inconsistencies and not unsupported:
            return None
        
        result = {
            "type": "VCI",
            "description": "Value Constraint Inconsistency"
        }
        
        if inconsistencies:
            result["inconsistencies"] = inconsistencies
        
        if unsupported:
            result["unsupportedConstraints"] = unsupported
        
        return result
    
    
    def validate(self, source_files: Dict[str, str]) -> List[Optional[Dict]]:
        """
        Main validation function.
        
        Args:
            source_files: Dictionary mapping source names to file paths
            
        Returns:
            List of validation reports (TCI, PPI, VCI)
        """
        # Load all SHACL graphs
        self.sources = {}
        for source_name, file_path in source_files.items():
            if file_path:
                try:
                    g = Graph()
                    g.parse(file_path, format='ttl')
                    self.sources[source_name] = g
                except Exception as e:
                    print(f"Error loading {source_name} from {file_path}: {e}", file=sys.stderr)
                    raise
        
        # Extract all shapes
        self.extract_all_shapes()
        
        # Run all checks
        report = []
        
        tci_report = self.check_target_class_inconsistency()
        report.append(tci_report)
        
        ppi_report = self.check_property_path_inconsistency()
        report.append(ppi_report)
        
        vci_report = self.check_constraint_inconsistency()
        report.append(vci_report)
        
        return report


# ============================================================================
# Command Line Interface
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="SHACL Consistency Validator - Compare two SHACL shape graphs for consistency"
    )
    parser.add_argument(
        "--shape1",
        type=str,
        required=True,
        help="Path to first SHACL shape file (Turtle format)"
    )
    parser.add_argument(
        "--shape2",
        type=str,
        required=True,
        help="Path to second SHACL shape file (Turtle format)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="../consistency_report.json",
        help="Path to write JSON report (default: ../consistency_report.json)"
    )
    
    args = parser.parse_args()
    
    # Validate inputs
    if not args.shape1 or not args.shape2:
        print("Error: Both --shape1 and --shape2 are required", file=sys.stderr)
        sys.exit(1)
    
    # Create source files mapping
    source_files = {
        args.shape1: args.shape1,
        args.shape2: args.shape2
    }
    
    # Run validation
    validator = SHACLConsistencyValidator()

    report = validator.validate(source_files)
    
    # Write report
    with open(args.output, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"Validation report written to {args.output}")
    
    # Print summary
    for item in report:
        if item:
            if item["type"] == "TCI":
                count = len(item.get("inconsistencies", []))
                if count > 0:
                    print(f"  - Found {count} target class inconsistencies")
            elif item["type"] == "PPI":
                count = len(item.get("inconsistencies", []))
                if count > 0:
                    print(f"  - Found {count} property path inconsistencies")
            elif item["type"] == "VCI":
                inc_count = len(item.get("inconsistencies", []))
                unsup_count = len(item.get("unsupportedConstraints", []))
                if inc_count > 0:
                    print(f"  - Found {inc_count} value constraint inconsistencies")
                if unsup_count > 0:
                    print(f"  - Found {unsup_count} unsupported constraints")
    
    # Check if all clean
    has_issues = any(
        item and (
            len(item.get("inconsistencies", [])) > 0 or 
            len(item.get("unsupportedConstraints", [])) > 0
        )
        for item in report
    )
    
    if not has_issues:
        print("No inconsistencies found - shapes are consistent!")


if __name__ == "__main__":
    main()

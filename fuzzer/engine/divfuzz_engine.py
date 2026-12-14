#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pprint

from utils import settings

import os
import random
import math
import time
import cProfile
import pstats
from utils.utils import *
from engine.fitness import fitness_function, compute_branch_coverage_fitness, compute_data_dependency_fitness, divfuzz_fitness_value
from functools import wraps

from .components import Individual, Population
from utils.variant_ops import resolve_variant, variant_flags

def do_profile(filename, sortby='tottime'):
    '''
    Constructor for function profiling decorator.
    '''
    def _do_profile(func):
        '''
        Function profiling decorator.
        '''
        @wraps(func)
        def profiled_func(*args, **kwargs):
            '''
            Decorated function.
            '''
            # Flag for doing profiling or not.
            DO_PROF = os.getenv('PROFILING')

            if DO_PROF:
                profile = cProfile.Profile()
                profile.enable()
                result = func(*args, **kwargs)
                profile.disable()
                ps = pstats.Stats(profile).sort_stats(sortby)
                ps.dump_stats(filename)
            else:
                result = func(*args, **kwargs)
            return result
        return profiled_func

    return _do_profile


class StatVar(object):
    def __init__(self, name):
        '''
        Descriptor for statistical variables which need to be memoized when
        engine is running.
        '''
        # Protected.
        self.name = '_{}'.format(name)

    def __get__(self, engine, cls):
        '''
        Getter.
        '''
        stat_var = getattr(engine, self.name)
        if stat_var is None:
            if 'min' in self.name and 'ori' in self.name:
                stat_var = engine.population.min(engine.ori_fitness)
            elif 'min' in self.name:
                stat_var = engine.population.min(engine.fitness)
            elif 'max' in self.name and 'ori' in self.name:
                stat_var = engine.population.max(engine.ori_fitness)
            elif 'max' in self.name:
                stat_var = engine.population.max(engine.fitness)
            elif 'mean' in self.name and 'ori' in self.name:
                stat_var = engine.population.mean(engine.ori_fitness)
            elif 'mean' in self.name:
                stat_var = engine.population.mean(engine.fitness)
            setattr(engine, self.name, stat_var)
        return stat_var

    def __set__(self, engine, value):
        '''
        Setter.
        '''
        setattr(engine, self.name, value)

class DivFuzzEngine:
    """
    DivFuzz Engine with Diversity-Based Optimization
    
    Features:
    - Population-based fitness function (considers group performance)
    - Diversity-based selection (maintains population diversity)
    - Enhanced crossover for diversity (promotes diverse offspring)
    """
    
    def __init__(self, population, generator, selection, crossover, mutation, args, fitness=None, analysis=None):
        self.logger = initialize_logger("DivFuzzEngine")
        self.population = population
        self.generator = generator
        self.args = args
        self.analysis = [] if analysis is None else [a() for a in analysis]
        self.fitness = fitness
        self.selection = selection
        self.crossover = crossover
        self.mutation = mutation
        # Default fitness functions.
        self.ori_fitness = None if self.fitness is None else self.fitness
        
        self.data_dependency_weight = args.data_dependency_weight if hasattr(args, 'data_dependency_weight') else 1.0
        self.branch_weight = args.branch_weight if hasattr(args, 'branch_weight') else 1.0
        self.unique_branch_weight = args.unique_branch_weight if hasattr(args, 'unique_branch_weight') else 2.0

        # Ablation variant (U/S/X toggled 1:1). None keeps the legacy behaviour,
        # where the uniqueness term was always applied.
        self.variant = resolve_variant(args)
        self.use_unique = True if self.variant is None else variant_flags(self.variant)["unique"]
        
        # Archive of best diverse solutions
        self.archive = []
        self.archive_size = 20
        
        # Track population diversity over time
        self.diversity_history = []

        # Per-generation timing of the phenotypic-distance selection fallback.
        self.selection_diversity_per_generation = []

        # Store current generation number.
        self.current_generation = -1  # Starts from 0.
        
    @do_profile(filename='divfuzz_engine_run.prof')
    def run(self, env, ng):
        """Main evolution loop with divfuzz fitness and diversity maintenance"""
        self.logger.info("Starting DivFuzz Evolutionary Engine")
        self.logger.info(f"Population size: {self.population.size}, Generations: {ng}")
        self.logger.info("Weights:")
        self.logger.info(f"-> Data Dependency: {self.data_dependency_weight}")
        self.logger.info(f"-> Branch coverage: {self.branch_weight}")
        self.logger.info(f"-> Unique Branch coverage: {self.unique_branch_weight}")
        self.logger.info(f"-> Variant: {self.variant} (uniqueness={self.use_unique})")

        self.env = env
        # Persist the ablation metadata with the run results.
        self.env.results["variant"] = self.variant
        self.env.results["uniqueness"] = self.use_unique

        try: 
            execution_begin = time.time()

            for a in self.analysis:
                a.setup(ng=ng, engine=self)
                a.register_step(g=-1, population=self.population, engine=self)
            
             # Enter evolution iteration.
            g = 0
            while g < ng or settings.GLOBAL_TIMEOUT:
                if settings.GLOBAL_TIMEOUT and time.time() - execution_begin >= settings.GLOBAL_TIMEOUT:
                    break
                
                self.current_generation = g

                # The current population was executed at the end of the previous
                # iteration (or in the setup step for g = 0).
                # Calculate divfuzz fitness (individual + population-based)
                fitness_scores = self._calculate_divfuzz_fitness(env)

                def fitness_lookup(individual, _scores=fitness_scores):
                    return _scores.get(individual.hash, 0.0)

                # Create new generation using diversity-aware operators
                new_population = []

                base_time = getattr(self.selection, 'diversity_time', 0.0)
                base_calls = getattr(self.selection, 'diversity_calls', 0)
                base_evals = getattr(self.selection, 'distance_evaluations', 0)

                while len(new_population) < self.population.size:
                    # Diversity-based selection
                    parents = self.selection.select(self.population, fitness=fitness_lookup)
                    
                    # Crossover.
                    children = self.crossover.cross(*parents)
                    # Mutation.
                    children = [self.mutation.mutate(child, self) for child in children]
                    # Collect children.
                    new_population.extend(children)

                self.selection_diversity_per_generation.append({
                    "generation": g + 1,
                    "time_elapsed": time.time() - self.env.execution_begin,
                    "time": getattr(self.selection, 'diversity_time', 0.0) - base_time,
                    "calls": getattr(self.selection, 'diversity_calls', 0) - base_calls,
                    "evaluations": getattr(self.selection, 'distance_evaluations', 0) - base_evals,
                })
                    
                
                # Replace population
                self.population.individuals = new_population[:self.population.size]

                # Logging
                best_fitness = max(fitness_scores.values())
                avg_fitness = sum(fitness_scores.values()) / len(fitness_scores)
                
                self.logger.info(f"Generation {g + 1}/{ng} | "
                            f"Best Fitness: {best_fitness:.2f} | "
                            f"Avg Fitness: {avg_fitness:.2f}")

                # Execute the newly bred generation (same order as ConFuzzius).
                self._execute_population(g)
                
                g += 1
        except Exception as e:
            # Log exception info.
            msg = '{} exception is catched'.format(type(e).__name__)
            self.logger.exception(msg)
            raise e
        finally:
            # Persist phenotypic-distance timing before finalizers write results.
            # `time` values are CPU seconds (process_time) of the D_ph search only.
            if hasattr(self.selection, 'diversity_time'):
                total_time = self.selection.diversity_time
                calls = self.selection.diversity_calls
                select_calls = self.selection.select_calls
                self.env.results["selection_diversity"] = {
                    "total_time": total_time,
                    "calls": calls,
                    "select_calls": select_calls,
                    "distance_evaluations": self.selection.distance_evaluations,
                    "avg_time_per_call": (total_time / calls) if calls else 0.0,
                    "call_ratio": (calls / select_calls) if select_calls else 0.0,
                    "per_generation": self.selection_diversity_per_generation,
                }

            # Perform the analysis post processing.
            for a in self.analysis:
                a.finalize(population=self.population, engine=self)
    
    def _execute_population(self, generation):
        """Execute all individuals in the population"""
        if hasattr(self, 'analysis') and self.analysis:
            for analyzer in self.analysis:
                if hasattr(analyzer, 'env'):
                    # Execute the transaction to populate coverage
                    analyzer.register_step(g=generation, population=self.population, engine=self)
    
    def _calculate_divfuzz_fitness(self, env):
        """
        Calculate the additive DivFuzz fitness:
            Phi = d*f_delta + b*f_beta + u*(f_mu + 1)
        with the uniqueness term only when the U mechanism is on (so base is the
        ConFuzzius fitness) and the data-dependency term gated like ConFuzzius.
        """
        fitness_scores = {}
        branch_coverage = {}
        data_dependencie = {}
        use_data_dependency = getattr(env.args, "data_dependency", 0)
        
        if self.use_unique:
            unique_contributions = self._calculate_divfuzz_unique_contribution(env)
        else:
            # Variant without U: the uniqueness term is absent.
            unique_contributions = {ind.hash: 0.0 for ind in self.population.individuals}

        for individual in self.population.individuals:
            branch_coverage[individual.hash] = compute_branch_coverage_fitness(env.individual_branches[individual.hash], env.code_coverage)
            if use_data_dependency:
                data_dependencie[individual.hash] = compute_data_dependency_fitness(individual, env.data_dependencies)
            else:
                data_dependencie[individual.hash] = 0.0
        
        
        for individual in self.population.individuals:
            individual_hash = individual.hash
            fitness_scores[individual_hash] = divfuzz_fitness_value(
                f_delta=data_dependencie[individual_hash],
                f_beta=branch_coverage[individual_hash],
                f_mu=unique_contributions[individual_hash],
                d=self.data_dependency_weight,
                b=self.branch_weight,
                u=self.unique_branch_weight,
                use_unique=self.use_unique,
            )
        
        return fitness_scores
        
    def _calculate_divfuzz_unique_contribution(self, env):
        """
        Calculation of unique contributions
        """
        # Build coverage data
        branch_coverage = {}  # (jumpi, dest) -> set of individual hashes
        individual_coverage = {}  # individual hash -> set of (jumpi, dest)
        valid_individuals = set()
        
        # Single pass to build all data structures
        for individual in self.population.individuals:
            individual_hash = individual.hash
            if individual_hash not in env.individual_branches:
                continue
                
            valid_individuals.add(individual_hash)
            individual_branches = set()
            
            for jumpi, destinations in env.individual_branches[individual_hash].items():
                for dest, covered in destinations.items():
                    if covered:
                        branch = (jumpi, dest)
                        individual_branches.add(branch)
                        
                        if branch not in branch_coverage:
                            branch_coverage[branch] = set()
                        branch_coverage[branch].add(individual_hash)
            
            individual_coverage[individual_hash] = individual_branches
        
        unique_contributions = {}
        
        for individual_hash, branches in individual_coverage.items():
            unique_count = 0
            
            for branch in branches:
                covering_individuals = branch_coverage[branch]
                
                # Unique contribution
                if len(covering_individuals) == 1:
                    unique_count += 1
            
            unique_contributions[individual_hash] = float(unique_count)
        
        # Handle individuals without coverage data
        for individual in self.population.individuals:
            if individual.hash not in valid_individuals:
                unique_contributions[individual.hash] = 0.0
        
        return unique_contributions

    def fitness_register(self, fn):
            '''
            A decorator for fitness function register.
            '''
            @wraps(fn)
            def _fn_with_fitness_check(indv):
                '''
                A wrapper function for fitness function with fitness value check.
                '''
                # Check indv type.
                if not isinstance(indv, Individual):
                    raise TypeError('indv\'s class must be Individual or a subclass of Individual')

                # Check fitness.
                fitness = fn(indv)
                is_invalid = (type(fitness) is not float) or (math.isnan(fitness))
                if is_invalid:
                    msg = 'Fitness value(value: {}, type: {}) is invalid'
                    msg = msg.format(fitness, type(fitness))
                    raise ValueError(msg)
                return fitness

            self.fitness = _fn_with_fitness_check
            if self.ori_fitness is None:
                self.ori_fitness = _fn_with_fitness_check

    def _update_statvars(self):
        '''
        Private helper function to update statistic variables in PSO engine, like
        maximum, minimum and mean values.
        '''
        # Wrt original fitness.
        self.ori_fmax = self.population.max(self.ori_fitness)
        self.ori_fmin = self.population.min(self.ori_fitness)
        self.ori_fmean = self.population.mean(self.ori_fitness)

        # Wrt decorated fitness.
        self.fmax = self.population.max(self.fitness)
        self.fmin = self.population.min(self.fitness)
        self.fmean = self.population.mean(self.fitness)
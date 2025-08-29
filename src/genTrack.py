'''
GenTrack: A New Generation of Multi-Object Tracking
Maintenance: Toan Van Nguyen, email: toanvn@mmmi.sdu.dk
'''

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from genTrackVisualization import particle_visualization, detection_visualization, tracking_visualization, warn_tracks_visualization

# To debug the velocities of targets, by online plotting velocities of a target
from velDebug import VelocityOnlinePlot

# Tracking parameters
DIMS = 4                    # (DO NOT CHANGE) 4 is the state space of a single state, fixed value for bounding box (u, v, w, h)
MAX_PENALTY = 1.0           # (DO NOT CHANGE) Max value of track penalty. Here, max penalty is constant as 1.0 to adapt the probability manner. 
CAM_FPS = 30                # Camera frames per second, which is used to record images. If this value is unknown, you can set an approximate value
HIST_BUFFER = 30            # The maximum number of previous optimal states of a track, used for its velocity regression   
ID_TIMEOUT = 50             # Frames before a warn track is deleted, track age and penalty should be adjusted depending on ID_TIMEOUT
DETECTION_THRESH = 0.86     # Detection confidence threshold to decide if a new track is created
TRACK_RECOVERY = 0.90       # If the best fitness particle of warn track, has fitness to its optimal state, bigger than this threshold, its age and penalty will be reduced 

# Particle parameters
SAMPLING_TYPE = 'target'    # Sampling from previous optimal states of targets ('target'), or from previous particles ('particle')
N_PARTICLES = 8             # Number of particles for each object at each frame
MAX_EPOCHS = 5              # Maximum number of PSO iterations
PSO_FITNESS = 0.9           # Convergence fitness threshold of PSO
RESAMPLE = 'global'         # Resampling particles (with low history fitness) post-PSO, here 'global': replace these particles by their global bests, 'discard': discard all these particles, 'None': keep all these particles (without resampling)
RESAMPLE_THRESH = 0.7       # Particles with history fitness less than this threshold will be considered for resampling ('global' or 'discard')

########### We can enlarge the exploration by increasing exploration gains in particle_generation, bound_factor in update_velocity_position

class GenTrack:

    def __init__(self, level='Simple'):
        self.level = level.capitalize()
        self.targets = []                   # Contain all states of current targets
        self.track_ids = []                 # Contain all IDs of current targets
        self.velocities = []                # Contain all velocities of current targets
        self.tracks_lost_count = {}         # Contain all numbers of consecutively unmatched frames of current targets
        self.tracks_age = {}                # Contain all ages of current targets
        self.track_penalties = {}           # Contain all penalties of current targets
        self.track_histories = {}           # Contain maximum "HIST_BUFFER" optimal states of objects in previous frames
        self.next_id = 0
        self.previous_frame = None
        self.particles = []                 # Contain all particles of current targets
        self.track_classes = []             # Contain all status (if applicable) of current targets

        # Create HOG descriptor
        self.win_width = 32
        self.win_height = 32  # Can be 64 for human tracking 
        winSize = (self.win_width, self.win_height)
        blockSize = (16, 16)
        blockStride = (8, 8)
        cellSize = (8, 8)
        nbins = 9   
        self.hog = cv2.HOGDescriptor(winSize, blockSize, blockStride, cellSize, nbins) 

        #self.velPlot = VelocityOnlinePlot(target_id=28, M = 200, integratedVel=True)

    ######################################################################################################################################################
    ##################################################### GenTrack: Common Operators and Functions  ######################################################

    def targets2particles(self, targets, velocities):
        """
        'targets' and 'velocities': previous states and updated velocities of targets, respectively
        """

        vel_explore = np.array([0.25, 0.25, 0.25, 0.25])        # velocity noises as 'vel_explore' time of size
        state_explore = np.array([0.25, 0.25, 0.25, 0.25])      # state noises as 'state_explore' time of size
        vel_contribute = 0.5                                    # contribution of velocity to update final position and size
        state_contribute = 1.0 - vel_contribute                 # contribution of state to update final position and size

        # Proposals and particles (For each target, using its previous state and velocity). 
        proposal = np.copy(targets)

        # Static particles, by copying previous optimal states of targets
        static_particles = [np.hstack([np.tile(target, (1, 1)), np.zeros((1, DIMS))]) for target in proposal]

        # Dynamic particles: Update proposals by motion model and noise to generate particles for each object
        dynamic_particles = []
        for i, target in enumerate(targets):
            # Max motions of 'u' and 'w' should be the value of 'w'
            # Max motions of 'v' and 'h' should be the value of 'h'
            max_horizontal_motion = target[2]
            max_vertical_motion = target[3]

            # Separate velocities of centers (only motion changes' effects) and box sizes (motion + pose changes' effects) 
            clipped_velocity_u = np.clip(velocities[i, 0], -2.0*max_horizontal_motion, 2.0*max_horizontal_motion)
            clipped_velocity_v = np.clip(velocities[i, 1], -2.0*max_vertical_motion, 2.0*max_vertical_motion)
            clipped_velocity_w = np.clip(velocities[i, 2], -max_horizontal_motion, max_horizontal_motion)
            clipped_velocity_h = np.clip(velocities[i, 3], -max_vertical_motion, max_vertical_motion)
            clipped_velocities = np.array([clipped_velocity_u, clipped_velocity_v, clipped_velocity_w, clipped_velocity_h])

            _vel_explore = vel_explore.copy()
            _state_explore = state_explore.copy()
            _wh_ratio = max_horizontal_motion / max_vertical_motion
            #if clipped_velocity_u == 0.0 and clipped_velocity_v == 0.0:
            #    _vel_explore[:2] = 2.0 * vel_explore[:2]

            if _wh_ratio < 1.0:
                _vel_explore[3] = _wh_ratio * vel_explore[3]
                _state_explore[3] = _wh_ratio * state_explore[3]
            else:
                _vel_explore[2] = vel_explore[2] / _wh_ratio
                _state_explore[2] = state_explore[2] / _wh_ratio

            random_velocity_noise_u = np.random.uniform(-max_horizontal_motion, max_horizontal_motion, (N_PARTICLES - 1, 1))
            random_velocity_noise_v = np.random.uniform(-max_vertical_motion, max_vertical_motion, (N_PARTICLES - 1, 1))
            random_velocity_noise_w = np.random.uniform(-max_horizontal_motion, max_horizontal_motion, (N_PARTICLES - 1, 1))
            random_velocity_noise_h = np.random.uniform(-max_vertical_motion, max_vertical_motion, (N_PARTICLES - 1, 1))
            random_velocity_noise = np.hstack([_vel_explore[0]*random_velocity_noise_u, _vel_explore[1]*random_velocity_noise_v, _vel_explore[2]*random_velocity_noise_w, _vel_explore[3]*random_velocity_noise_h])
            velocity_with_noise = np.tile(clipped_velocities, (N_PARTICLES - 1, 1)) + random_velocity_noise

            noise_pos_u = np.random.uniform(-max_horizontal_motion, max_horizontal_motion, (N_PARTICLES - 1, 1)) 
            noise_pos_v = np.random.uniform(-max_vertical_motion, max_vertical_motion, (N_PARTICLES - 1, 1))
            noise_size_w = np.random.uniform(-max_horizontal_motion, max_horizontal_motion, (N_PARTICLES - 1, 1)) 
            noise_size_h = np.random.uniform(-max_vertical_motion, max_vertical_motion, (N_PARTICLES - 1, 1))
            random_pose_noise = np.hstack([_state_explore[0]*noise_pos_u, _state_explore[1]*noise_pos_v, _state_explore[2]*noise_size_w, _state_explore[3]*noise_size_h])
            particle_positions = np.tile(proposal[i, :2], (N_PARTICLES - 1, 1)) + vel_contribute * velocity_with_noise[:, :2] + state_contribute * random_pose_noise[:, :2]
            particle_sizes = np.tile(proposal[i, 2:], (N_PARTICLES - 1, 1)) + vel_contribute * velocity_with_noise[:, 2:] + state_contribute * random_pose_noise[:, 2:]

            dynamic_particles_target = np.hstack([particle_positions, particle_sizes, velocity_with_noise])
            dynamic_particles.append(dynamic_particles_target)

        # Full set of particles (particle: [u, v, w, h, du, dv, dw, dh])
        particles = [np.vstack([static, dynamic]) for static, dynamic in zip(static_particles, dynamic_particles)]

        return particles
    
    def particles2particles(self, previous_particles, targets, target_velocities):
        """
        'previous_particles', 'targets' and 'velocities': previous particles, states and updated velocities of targets, respectively
        """

        vel_explore = np.array([0.25, 0.25, 0.25, 0.25])        # velocity noises as 'vel_explore' time of size
        state_explore = np.array([0.25, 0.25, 0.25, 0.25])      # state noises as 'state_explore' time of size
        vel_contribute = 0.5                                    # contribution of velocity to update final position and size
        state_contribute = 1.0 - vel_contribute                 # contribution of state to update final position and size

        # "particles" and "targets" have same indices
        particles = [] 
        for target_idx, target_particles in enumerate(previous_particles):
            target_dynamic_particles = []
            target = targets[target_idx]
            velocity = target_velocities[target_idx]
            for i, particle in enumerate(target_particles):
                particle_pos = particle[:4]         #target
                particle_pos[2:] = target[2:]       #
                particle_vel = velocity             #particle[4:]
                # Max motions of 'u' and 'w' should be the value of 'w'
                # Max motions of 'v' and 'h' should be the value of 'h'
                max_horizontal_motion = target[2]   # particle_pos[2]
                max_vertical_motion = target[3]     # particle_pos[3]

                # Separate velocities of centers (only motion changes' effects) and box sizes (motion + pose changes' effects) 
                clipped_velocity_u = np.clip(particle_vel[0], -2.0*max_horizontal_motion, 2.0*max_horizontal_motion)
                clipped_velocity_v = np.clip(particle_vel[1], -2.0*max_vertical_motion, 2.0*max_vertical_motion)
                clipped_velocity_w = np.clip(particle_vel[2], -max_horizontal_motion, max_horizontal_motion)
                clipped_velocity_h = np.clip(particle_vel[3], -max_vertical_motion, max_vertical_motion)
                clipped_velocities = np.array([clipped_velocity_u, clipped_velocity_v, clipped_velocity_w, clipped_velocity_h])  

                _vel_explore = vel_explore.copy()
                _state_explore = state_explore.copy()
                _wh_ratio = max_horizontal_motion / max_vertical_motion
                #if clipped_velocity_u == 0.0 and clipped_velocity_v == 0.0:
                #    _vel_explore[:2] = 2.0 * vel_explore[:2]

                if _wh_ratio < 1.0:
                    _vel_explore[3] = _wh_ratio * vel_explore[3]
                    _state_explore[3] = _wh_ratio * state_explore[3]
                else:
                    _vel_explore[2] = vel_explore[2] / _wh_ratio
                    _state_explore[2] = state_explore[2] / _wh_ratio
                
                random_velocity_noise_u = np.random.uniform(-max_horizontal_motion, max_horizontal_motion)
                random_velocity_noise_v = np.random.uniform(-max_vertical_motion, max_vertical_motion)
                random_velocity_noise_w = np.random.uniform(-max_horizontal_motion, max_horizontal_motion)
                random_velocity_noise_h = np.random.uniform(-max_vertical_motion, max_vertical_motion)
                random_velocity_noise = np.hstack([_vel_explore[0]*random_velocity_noise_u, _vel_explore[1]*random_velocity_noise_v, _vel_explore[2]*random_velocity_noise_w, _vel_explore[3]*random_velocity_noise_h])
                velocity_with_noise = clipped_velocities + random_velocity_noise

                noise_pos_u = np.random.uniform(-max_horizontal_motion, max_horizontal_motion) 
                noise_pos_v = np.random.uniform(-max_vertical_motion, max_vertical_motion)
                noise_size_w = np.random.uniform(-max_horizontal_motion, max_horizontal_motion) 
                noise_size_h = np.random.uniform(-max_vertical_motion, max_vertical_motion)
                random_pose_noise = np.array([_state_explore[0]*noise_pos_u, _state_explore[1]*noise_pos_v, _state_explore[2]*noise_size_w, _state_explore[3]*noise_size_h])

                particle_positions = particle_pos[:2] + vel_contribute * velocity_with_noise[:2] + state_contribute * random_pose_noise[:2]
                particle_sizes = particle_pos[2:] + vel_contribute * velocity_with_noise[2:] + state_contribute * random_pose_noise[2:]
                dynamic_particles_target = np.hstack([particle_positions, particle_sizes, velocity_with_noise])
                target_dynamic_particles.append(dynamic_particles_target)
            particles.append(target_dynamic_particles)
        return particles
    
    def particle_generation(self, targets, target_velocities, previous_particles, sampling_type):
        """
        'previous_particles', 'targets', 'velocities', and 'sampling_type': previous particles, states and updated velocities of targets, and type of particle generation, respectively
        """

        if sampling_type == 'target':
            particles = self.targets2particles(targets, target_velocities)
            #print(particles)
        elif sampling_type == 'particle':
            particle_based_particles = self.particles2particles(previous_particles, targets, target_velocities)
            #print("Particle based particles:",len(particle_based_particles))
            new_targets = targets[len(previous_particles):]
            new_target_vels = target_velocities[len(previous_particles):]
            target_based_particles = self.targets2particles(new_targets, new_target_vels)
            #print("Target based particles:",len(target_based_particles))
            # Particles of existing targets must be first, then particles of new targets => match to indices of "targets"
            if len(target_based_particles) > 0:
                particles = np.vstack([particle_based_particles, target_based_particles])
            else:
                particles = particle_based_particles
            #print(particles)
        else:
            particles = []
            print("Check again sampling_type ...")            
        # Full set of particles (particle: [u, v, w, h, du, dv, dw, dh])
        particles = np.array(particles)
        return particles

    # Now, resizing both areas inside boxes into (self.win_width, self.win_height), at every frame to make the comparison much faster
    # Resizing both 'box1 = [u1, v1, w1, h1]' and 'box2 = [u2, v2, w2, h2]' to the size of [(u1+u2)/2, (h1+h2)/2], or we can also resize 1 box to another one, then compare HoG of 2 resized boxes.
    # But the computation will be much slower since HoG has to adjust internal settings to deal with different size. 
    def HoG_compare(self, box1, frame1, box2, frame2):
        """
        box1: a bounding box in frame1
        box2: a bounding box in frame2
        """

        u1, v1, w1, h1 = box1[:4]
        u2, v2, w2, h2 = box2[:4]

        h_img1, w_img1 = frame1.shape[:2]
        x11 = max(0, int(u1)); y11 = max(0, int(v1)); x12 = min(w_img1, int(u1+w1)); y12 = min(h_img1, int(v1+h1))
        h_img2, w_img2 = frame2.shape[:2]
        x21 = max(0, int(u2)); y21 = max(0, int(v2)); x22 = min(w_img2, int(u2+w2)); y22 = min(h_img2, int(v2+h2))
        if x12 <= x11 or y12 <= y11 or x22 <= x21 or y22 <= y21:
            return -1.0
        
        roi1 = frame1[y11:y12, x11:x12]
        roi2 = frame2[y21:y22, x21:x22]

        # Average of 2 bounding boxes  
        #w_avg = int((w1 + w2) / 2)
        #h_avg = int((h1 + h2) / 2)
        #w_avg = max(w_avg, h_avg)
        #h_avg = w_avg
        # If we do not set same size for HoG input, the process will be slow down => set same size will make process much faster

        w_avg = self.win_width
        h_avg = self.win_height

        resized1 = cv2.resize(roi1, (w_avg, h_avg))
        resized2 = cv2.resize(roi2, (w_avg, h_avg))
        #print("Resized Image 1 shape",resized1.shape)
        #print("Resized Image 2 shape", resized2.shape)

        if len(resized1.shape) == 3:
            resized1 = cv2.cvtColor(resized1, cv2.COLOR_BGR2GRAY)
        if len(resized2.shape) == 3:
            resized2 = cv2.cvtColor(resized2, cv2.COLOR_BGR2GRAY)

        #print("Grayscale Image 1 shape",resized1.shape)
        #print("Grayscale Image 2 shape", resized2.shape)

        # Ensure the images are uint8 and single-channel
        resized1 = resized1.astype(np.uint8)
        resized2 = resized2.astype(np.uint8)

        try:
            hog1 = self.hog.compute(resized1)
            hog2 = self.hog.compute(resized2)
            #print("HoG1 shape", hog1)
            #print("HoG2 shape", hog2)

            norm1 = np.linalg.norm(hog1)
            norm2 = np.linalg.norm(hog2)
            #print("Norm of HOG1:", np.linalg.norm(hog1))
            #print("Norm of HOG2:", np.linalg.norm(hog2))

            if norm1 == 0 or norm2 == 0:
                return 0.0
            else:        
                similarity = np.dot(hog1, hog2.T) / (norm1 * norm2)
                #print("Similarity", similarity)
                return similarity
        except cv2.error as e:
            print(f"[HoG] OpenCV error: {e}")
            return -1.0
        except Exception as e:
            print(f"[HoG] General error: {e}")
            return -1.0

    # The distance (Euler distance) between the 2 states
    def box_distance(self, box1, box2):
        u1, v1, w1, h1 = box1[:4]             # box1 state 
        u2, v2, w2, h2 = box2[:4]             # box2 state 
        distance = np.sqrt((u1 - u2) ** 2 + (v1 - v2) ** 2 + (w1 - w2) ** 2 + (h1 - h2) ** 2)
        return distance

    # PSO individual fitness measurement
    def individual_fitness(self, prev_box, prev_frame, current_box, current_frame):
        """
        prev_box: a bounding box in prev_frame
        current_box: a bounding box in current_frame
        """

        lambda_motion = 0.6                                     # Weight for the motion consistency term
        lambda_similarity = 1.0 - lambda_motion                 # Weight for the apperance similarity term
        # Motion consistency term (Euler distance)
        motion_distance = self.box_distance(prev_box, current_box)

        _wh_ratio = prev_box[2] / prev_box[3]
        if _wh_ratio < 1.0:
            max_dist = 0.8 * (np.sqrt(prev_box[2] * prev_box[2] + _wh_ratio * _wh_ratio * prev_box[3] * prev_box[3]))
        else:
            max_dist = 0.8 * (np.sqrt(prev_box[2] * prev_box[2] + (prev_box[3]/ _wh_ratio) * (prev_box[3]/ _wh_ratio))) 


        #max_dist = 1.2 * (np.sqrt(prev_box[2] * prev_box[2] + prev_box[3] * prev_box[3]) + np.sqrt(current_box[2] * current_box[2] + current_box[3] * current_box[3]))
        motion_bounded = 1.0 * min(motion_distance, max_dist)

        #motion_score = motion_bounded / max_dist 
        #similarity = self.HoG_compare(prev_box, prev_frame, current_box, current_frame)
        # Combine fitness score: HoG similarity - motion consistency penalty
        #fitness_score = similarity - lambda_motion * motion_score
        
        motion_cost = motion_bounded / max_dist
        motion_fitness = 1.0 - motion_cost
        similarity_fitness = self.HoG_compare(prev_box, prev_frame, current_box, current_frame)
        # Combine fitness score: similarity_fitness + motion_fitness
        fitness_score = lambda_similarity * similarity_fitness + lambda_motion * motion_fitness
       # print("Similarity fitness: %f, Individual Fitness: %f"%(similarity_fitness, fitness_score))

        return fitness_score, similarity_fitness

    # Update velocity and position for each particle
    def update_velocity_position(self, particle, personal_best, global_best, w, c1, c2, target_prev_state):
        """
        particle: a particle during PSO
        personal_best: the current personal best of particle
        global_best: the current global best of particle
        w, c1, c2: Inertia weight, cognitive weight, and social weight for PSO velocity updates
        target_prev_state: previous optimal state of particle's target
        """
        
        # Bound the updated particles:
        bound_factor = 3.0
        distance_threshold = bound_factor * np.sqrt(target_prev_state[2] * target_prev_state[2] + target_prev_state[3] * target_prev_state[3])
        
        r1, r2 = np.random.random(4), np.random.random(4)
        if global_best is not None:
            # Update velocity
            velocity = w * particle[4:] + c1 * r1 * (personal_best[:4] - particle[:4]) + c2 * r2 * (global_best[:4] - particle[:4])
            # Update position
            new_position = particle[:4] + velocity

            # Calculate motion consistency between current particle and previous optimal state
            motion_distance = self.box_distance(new_position, target_prev_state)
            # If the particle is too far from the previous optimal state, ignore it (skip update)
            if motion_distance > distance_threshold:
                return np.copy(particle)
            else:
                updated_particle = np.copy(particle)
                updated_particle[:4] = new_position
                updated_particle[4:] = velocity
                return updated_particle
        else:
            return particle

    # PSO optimization for particles, without social relationship between targets
    def individual_PSO_particles(self, targets, previous_frame, initial_particles, current_frame, num_iterations = MAX_EPOCHS, fitness_threshold = PSO_FITNESS, _resample = RESAMPLE, _resample_thres = RESAMPLE_THRESH):
        """
        targets: includes previous optimal states of targets in 'previous_frame'
        initial_particles: includes particles of targets in the 'current_frame'
        previous_frame and current_frame: are frames at previous and current time step, respectively
        """

        # Initialize PSO parameters
        w = 0.5     # Inertia weight
        c1 = 1.5    # Cognitive (personal) weight
        c2 = 1.5    # Social (global) weight
        consistent_rate = 0.5
        exploration_rate = 1.0 - consistent_rate

        # Create a copy of initial particles to hold the optimized particles
        optimized_particles = np.copy(initial_particles)
        
        # Personal best positions and fitness for each particle
        personal_bests = [[{'position': particle, 'fitness': -np.inf, 'pre_match': -np.inf, 'his_sim': -np.inf} for particle in target_particles] for target_particles in initial_particles]

        # Initialize global best positions and fitness for each target
        global_bests = [{'position': None, 'fitness': -np.inf, 'pre_match': -np.inf, 'his_sim': -np.inf} for _ in range(len(targets))]

        # Loop through the number of optimization iterations
        for iteration in range(num_iterations):
            # Loop through each target (with particles)
            for target_idx, target_particles in enumerate(optimized_particles):
                # Get the previous state of the target (which holds the previous optimal position [u, v, w, h])
                target_prev_state = targets[target_idx]  # Target's optimized state from the previous frame

            # Check if the target has already reached the fitness threshold
                if global_bests[target_idx]['fitness'] >= fitness_threshold:
                    #print(f"Target {target_idx} has already reached the fitness threshold, skipping its particles.")
                    continue  # Skip optimization for this target

                # Loop through each particle of the current target
                for i, particle in enumerate(target_particles):
                    # Fitness score between current particle and previous state (allow consistency)
                    fitness_from_previous_state, his_sim = self.individual_fitness(target_prev_state[:4], previous_frame, particle[:4], current_frame)
                    # Fitness score between current particle and its personal best (allow exploration)
                    fitness_from_personal_best, exp_sim = self.individual_fitness(personal_bests[target_idx][i]['position'][:4], current_frame, particle[:4], current_frame)
                    # Total fitness: Combine both fitness scores (from previous state and personal best)
                    fitness = consistent_rate * fitness_from_previous_state + exploration_rate * fitness_from_personal_best

                    # Update personal best (if its current fitness is better)
                    if fitness > personal_bests[target_idx][i]['fitness']:
                        personal_bests[target_idx][i]['position'] = np.copy(particle)
                        personal_bests[target_idx][i]['fitness'] = fitness
                        personal_bests[target_idx][i]['pre_match'] = fitness_from_previous_state
                        personal_bests[target_idx][i]['his_sim'] = his_sim

                        # Update global best (if current fitness is better for this target)
                        # If particle is identical to the previous optimal state while target is moving: if global best is identical to the previous optimal state => check again
                        # However, if the object is moving, the similarity will be different in consecutive frames even particle is identical to previous optimal state
                        if fitness > global_bests[target_idx]['fitness'] or global_bests[target_idx]['position'] is None:
                            global_bests[target_idx]['position'] = np.copy(particle)
                            global_bests[target_idx]['fitness'] = fitness
                            global_bests[target_idx]['pre_match'] = fitness_from_previous_state
                            global_bests[target_idx]['his_sim'] = his_sim 
                    
                # Update particle velocities and positions
                for i, particle in enumerate(target_particles):
                    optimized_particles[target_idx][i] = self.update_velocity_position(particle, personal_bests[target_idx][i]['position'], global_bests[target_idx]['position'], w, c1, c2, target_prev_state)
                
            # Check if all targets have reached the fitness threshold
            if all(global_bests[target_idx]['fitness'] >= fitness_threshold for target_idx in range(len(targets))):
                #print("All targets have reached the fitness threshold, stopping early!")
                #print("Optimized particles", optimized_particles)
                break

        #print("Optimized particles", optimized_particles)
        #print("Personal Best:", personal_bests)
        #print("Global best:", global_bests)

        if _resample == 'global':
            for target_idx, target_personals in enumerate(personal_bests):
                #print("Target idx:", target_idx)
                for i, personal_particle in enumerate(target_personals):
                    if personal_particle['pre_match'] < _resample_thres:
                        optimized_particles[target_idx][i] = global_bests[target_idx]['position']
                        #print("Target: %d, Particle: %d, Personal best: %f %f"%(target_idx, i, personal_particle['pre_match'], personal_particle['fitness']))
                        #print("Target %d particle %d is resampled"%(target_idx,i))
                #print("The number of particles of target %d is %d"%(target_idx,len(optimized_particles[target_idx])))
        elif _resample == 'discard':
            optimized_particles = optimized_particles.tolist()
            for target_idx, target_personals in enumerate(personal_bests):
                valid_indices = [i for i, personal_particle in enumerate(target_personals) if personal_particle['pre_match'] > _resample_thres]
                #for i, personal_particle in enumerate(target_personals):
                    #if personal_particle['pre_match'] <= _resample_thres:
                        #print("Target: %d, Particle: %d, Personal best: %f %f"%(target_idx, i, personal_particle['pre_match'], personal_particle['fitness']))                
                #print("Optimized particles:", optimized_particles[target_idx])
                #print("Valid indices:", valid_indices)
                tmp_row = optimized_particles[target_idx].copy()
                #print("Temp arrow:", tmp_row)
                filtered_row = [tmp_row[i] for i in valid_indices]
                optimized_particles[target_idx] = filtered_row
                #for i in valid_indices:
                    #print("Target %d particle %d is not resampled"%(target_idx,i))
                #print("The number of particles of target %d is %d"%(target_idx,len(optimized_particles[target_idx])))
            optimized_particles = np.array(optimized_particles, dtype=object)

        #print("Optimized particles after resampling", optimized_particles)

        # Return the optimized particles
        return optimized_particles, global_bests

    def find_neighbors(self, target_idx, targets, search_type = 'regular', range_type = 'square'):
        """
        target_idx: index of the target which we need to find its neighbors
        targets: list of all current target states
        search_type: adjust search range, 'regular' is used for PSO, 'extended' is used for updating warn track states
        range_type: define the range around target as circle or square
        """

        target_i = targets[target_idx]
        u_i, v_i, w_i, h_i = target_i[:4]

        if search_type == 'regular':
            radius = 0.25 * np.sqrt(w_i * w_i + h_i * h_i) # 1.0
        elif search_type == 'extended':
            radius = 0.5 * np.sqrt(w_i * w_i + h_i * h_i)  # 2.0
        else:
            radius = 0
            print("[Search type error] Check again neighbor search type ...")
        
        neighbors_i = []
        for j, target_j in enumerate(targets):
            if j == target_idx:
                continue
            u_j, v_j, _, _ = target_j[:4]

            if range_type == 'circle':
                dist = np.linalg.norm([u_i - u_j, v_i - v_j])
                if dist <= radius:
                    neighbors_i.append(j)  
            elif range_type == 'square':
                if (u_i - radius <= u_j <= u_i + radius) and (v_i - radius <= v_j <= v_i + radius):
                    neighbors_i.append(j) 
        # Return neighbor indices 
        return neighbors_i

    # Social fitness for PSO
    def social_fitness(self, particle, targets, velocities, target_neighbors):
        """
        particle: a particle of an object
        targets, velocities: includes all states, and velocity of current targets, respectively
        target_neighbors: includes all neighbors of particle's target
        """

        vel_effect = 0.3
        pos_effect = 1.0 - vel_effect

        particle_pos = particle[:4]
        particle_vel = particle[4:]
        social_pos = 0.0; social_vel = 0.0

        if len(target_neighbors) < 1:
            return 1.0
        
        for idx in target_neighbors:
            # Further distance, bigger fitness
            delta_pos = self.box_distance(particle_pos, targets[idx])
            max_delta_pos = 2.0 * np.sqrt(particle_pos[2] * particle_pos[2] + particle_pos[3] * particle_pos[3])
            delta_pos_bounded = 1.0 * min(delta_pos, max_delta_pos)
            social_pos += delta_pos_bounded / max_delta_pos 

            delta_vel = self.box_distance(particle_vel, velocities[idx])
            max_delta_vel = 3.0 * np.sqrt(particle_pos[2] * particle_pos[2] + particle_pos[3] * particle_pos[3])
            delta_vel_bounded = 1.0 * min(delta_vel, max_delta_vel)
            social_vel += delta_vel_bounded / max_delta_vel
        
        social_score = (pos_effect*social_pos + vel_effect*social_vel) / len(target_neighbors)
        return social_score   

    # PSO optimization for particles, leveraging social relationship of each target
    def social_PSO_particles(self, targets, velocities, previous_frame, initial_particles, current_frame, num_iterations = MAX_EPOCHS, fitness_threshold = PSO_FITNESS,  _resample = RESAMPLE, _resample_thres = RESAMPLE_THRESH):
        """
        targets and velocities: includes previous optimal states and velocities of targets in 'previous_frame', respectively
        initial_particles: includes particles of targets in the 'current_frame'
        previous_frame and current_frame: are frames at previous and current time step, respectively
        """

        # Initialize PSO parameters
        w = 0.5     # Inertia weight
        c1 = 1.5    # Cognitive (personal) weight
        c2 = 1.5    # Social (global) weight
        consistent_rate = 0.4
        social_rate = 0.2
        exploration_rate = 1.0 - consistent_rate - social_rate

        # Create a copy of initial particles to hold the optimized particles
        optimized_particles = np.copy(initial_particles)
        
        # Personal best positions and fitness for each particle
        personal_bests = [[{'position': particle, 'fitness': -np.inf, 'pre_match': -np.inf, 'his_sim': -np.inf} for particle in target_particles] for target_particles in initial_particles]

        # Initialize global best positions and fitness for each target
        global_bests = [{'position': None, 'fitness': -np.inf, 'pre_match': -np.inf, 'his_sim': -np.inf} for _ in range(len(targets))]

        # Neighbors of all targets
        neighbors = []
        for target_idx in range(len(targets)): 
            neighbors_idx = self.find_neighbors(target_idx, targets, search_type = 'regular', range_type = 'square')
            neighbors.append(neighbors_idx)
        #print("Neighbors of targets",neighbors)

        # Loop through the number of optimization iterations
        for iteration in range(num_iterations):
            # Loop through each target (with particles)
            for target_idx, target_particles in enumerate(optimized_particles):
                # Get the previous state of the target (which holds the previous optimal position [u, v, w, h])
                target_prev_state = targets[target_idx]  # Target's optimized state from the previous frame

            # Check if the target has already reached the fitness threshold
                if global_bests[target_idx]['fitness'] >= fitness_threshold:
                    #print(f"Target {target_idx} has already reached the fitness threshold, skipping its particles.")
                    continue  # Skip optimization for this target

                # Loop through each particle of the current target
                for i, particle in enumerate(target_particles):
                    # Fitness score between current particle and previous state (allow consistency)
                    fitness_from_previous_state, his_sim = self.individual_fitness(target_prev_state[:4], previous_frame, particle[:4], current_frame)
                    # Fitness score between current particle and its personal best (allow exploration)
                    fitness_from_personal_best, exp_sim = self.individual_fitness(personal_bests[target_idx][i]['position'][:4], current_frame, particle[:4], current_frame)
                    # Social contribution to fitness score
                    fitness_social = self.social_fitness(particle, targets, velocities, neighbors[target_idx])
                    # Total fitness: Combine both fitness scores (from previous state and personal best)
                    fitness = consistent_rate * fitness_from_previous_state + exploration_rate * fitness_from_personal_best + social_rate * fitness_social

                    #print(f"Social fitness of target {target_idx}", fitness_social)

                    # Update personal best (if its current fitness is better)
                    if fitness > personal_bests[target_idx][i]['fitness']:
                        personal_bests[target_idx][i]['position'] = np.copy(particle)
                        personal_bests[target_idx][i]['fitness'] = fitness
                        personal_bests[target_idx][i]['pre_match'] = fitness_from_previous_state
                        personal_bests[target_idx][i]['his_sim'] = his_sim

                        # Update global best (if current fitness is better for this target)
                        # If particle is identical to the previous optimal state while target is moving: if global best is identical to the previous optimal state => check again
                        # However, if the object is moving, the similarity will be different in consecutive frames even particle is identical to previous optimal state
                        if fitness > global_bests[target_idx]['fitness'] or global_bests[target_idx]['position'] is None:
                            global_bests[target_idx]['position'] = np.copy(particle)
                            global_bests[target_idx]['fitness'] = fitness
                            global_bests[target_idx]['pre_match'] = fitness_from_previous_state
                            global_bests[target_idx]['his_sim'] = his_sim
                    
                # Update particle velocities and positions
                for i, particle in enumerate(target_particles):
                    optimized_particles[target_idx][i] = self.update_velocity_position(particle, personal_bests[target_idx][i]['position'], global_bests[target_idx]['position'], w, c1, c2, target_prev_state)
                
            # Check if all targets have reached the fitness threshold
            if all(global_bests[target_idx]['fitness'] >= fitness_threshold for target_idx in range(len(targets))):
                #print("All targets have reached the fitness threshold, stopping early!")
                #print("Optimized particles", optimized_particles)
                break
            
        #print("Optimized particles", optimized_particles)
        #print("Personal Best:", personal_bests)
        #print("Global best:", global_bests)

        if _resample == 'global':
            for target_idx, target_personals in enumerate(personal_bests):
                #print("Target idx:", target_idx)
                for i, personal_particle in enumerate(target_personals):
                    if personal_particle['pre_match'] < _resample_thres:
                        optimized_particles[target_idx][i] = global_bests[target_idx]['position']
                        #print("Target: %d, Particle: %d, Personal best: %f %f"%(target_idx, i, personal_particle['pre_match'], personal_particle['fitness']))
                        #print("Target %d particle %d is resampled"%(target_idx,i))
                #print("The number of particles of target %d is %d"%(target_idx,len(optimized_particles[target_idx])))
        elif _resample == 'discard':
            optimized_particles = optimized_particles.tolist()
            for target_idx, target_personals in enumerate(personal_bests):
                valid_indices = [i for i, personal_particle in enumerate(target_personals) if personal_particle['pre_match'] > _resample_thres]
                #for i, personal_particle in enumerate(target_personals):
                #    if personal_particle['pre_match'] <= _resample_thres:
                #        print("Target: %d, Particle: %d, Personal best: %f %f"%(target_idx, i, personal_particle['pre_match'], personal_particle['fitness']))                
                #print("Optimized particles:", optimized_particles[target_idx])
                #print("Valid indices:", valid_indices)
                tmp_row = optimized_particles[target_idx].copy()
                #print("Temp arrow:", tmp_row)
                filtered_row = [tmp_row[i] for i in valid_indices]
                optimized_particles[target_idx] = filtered_row
                #for i in valid_indices:
                    #print("Target %d particle %d is not resampled"%(target_idx,i))
                #print("The number of particles of target %d is %d"%(target_idx,len(optimized_particles[target_idx])))
            optimized_particles = np.array(optimized_particles, dtype=object)

        #print("Optimized particles after resampling", optimized_particles)

        # Return the optimized particles
        return optimized_particles, global_bests, neighbors

    def compute_iou(self, box1, box2):
        """
        box1, box2: [u, v, w, h], where (u, v) is the center and (w, h) is the width and height of the bounding box.
        """
        # Calculate the coordinates of the intersection box
        x1_intersect = max(box1[0] - box1[2] / 2, box2[0] - box2[2] / 2)
        y1_intersect = max(box1[1] - box1[3] / 2, box2[1] - box2[3] / 2)
        x2_intersect = min(box1[0] + box1[2] / 2, box2[0] + box2[2] / 2)
        y2_intersect = min(box1[1] + box1[3] / 2, box2[1] + box2[3] / 2)
        
        # Calculate the area of the intersection
        intersect_width = max(0, x2_intersect - x1_intersect)
        intersect_height = max(0, y2_intersect - y1_intersect)
        intersection_area = intersect_width * intersect_height
        
        # Calculate the area of both boxes
        box1_area = box1[2] * box1[3]
        box2_area = box2[2] * box2[3]
        
        # Compute the IoU (intersection area / union area)
        union_area = box1_area + box2_area - intersection_area
        iou = intersection_area / union_area if union_area > 0 else 0.0
        
        return iou


    def cost_compute(self, particle, detection, cost_function, frame_width, frame_height):
        """
        particle[:4] and detection[:4] are [u, v, w, h]
        cost_function: type of cost function
        """

        particle_box = particle[:4]
        detection_box = detection[:4]

        _wh_ratio = detection_box[2] / detection_box[3]
        if _wh_ratio < 1.0:
            max_dist = 1.2 * (np.sqrt(detection[2] * detection[2] + _wh_ratio * _wh_ratio * detection[3] * detection[3]))
        else:
            max_dist = 1.2 * (np.sqrt(detection[2] * detection[2] + (detection[3]/ _wh_ratio) * (detection[3]/ _wh_ratio)))

        if detection_box[0] + detection_box[2] / 2 > 0.995 * frame_width or detection_box[0] + detection_box[2] / 2 < 0.005 * frame_width or detection_box[1] + detection_box[3] / 2 > 0.995 * frame_height or detection_box[1] + detection_box[3] / 2 < 0.005 * frame_height:
            max_dist = 0.65 * (np.sqrt(detection[2] * detection[2] + detection[3] * detection[3]))

        if np.linalg.norm(particle_box[2:]) / np.linalg.norm(detection_box[2:]) > 1.5 or np.linalg.norm(detection_box[2:]) / np.linalg.norm(particle_box[2:]) > 1.5:   
            max_dist /= 2.0
        
        if cost_function == 'IoU':
            iou = self.compute_iou(particle_box, detection_box)
            cost = 1.0 - iou
        elif cost_function == 'distance':
            #cost_tmp = 1.0 * np.linalg.norm(particle[:2] - detection[:2])  # Euclidean distance of boxes' centers
            cost_tmp = self.box_distance(particle_box, detection_box)
            #max_dist = (10.0 / CAM_FPS) * max_dist
            #max_dist = (10.0 / CAM_FPS) * (np.sqrt(detection[2] * detection[2] + detection[3] * detection[3]) + np.sqrt(particle_box[2] * particle_box[2] + particle_box[3] * particle_box[3]))
            cost_tmp = 1.0 * min(cost_tmp, max_dist)
            cost = cost_tmp / max_dist
        elif cost_function == 'combined':
            iou = self.compute_iou(particle_box, detection_box)
            cost_iou = 1.0 - iou
            #max_dist = (10.0 / CAM_FPS) * max_dist
            #cost_dist_tmp = 1.0 * np.linalg.norm(particle[:2] - detection[:2])  # Euclidean distance of boxes' centers
            cost_dist_tmp = self.box_distance(particle_box, detection_box)
            #max_dist = (10.0 / CAM_FPS) * (np.sqrt(detection[2] * detection[2] + detection[3] * detection[3]) + np.sqrt(particle_box[2] * particle_box[2] + particle_box[3] * particle_box[3]))
            cost_dist_tmp = 1.0 * min(cost_dist_tmp, max_dist)
            cost_dist = cost_dist_tmp / max_dist
            cost = cost_iou * cost_dist 
        return cost

    '''def hungarian_assignment_particle_approach(self, particles, detections, cost_function, frame_width, frame_height):
        """
        Solve the data association problem using the Hungarian algorithm, ensuring each target matches maximum one detection.
        
        particles: List of generated particles of targets
        detections: List of current detections 
        cost_function: String specifying the cost function used
        ==> Particles of same target can match to different detections  ==> Not global solution
        ==> Some targets with a bit lower cost (match to detections) can be ignored
        ==> Computation and memory are more costly
        """
        cost_match_threshold = 0.9

        flattened_particles = np.concatenate(particles)
        N = len(flattened_particles)    # Total number of particles of all targets, are flattened as 1-D array
        M = len(detections)             # Total number of detections
        cost_matrix = np.zeros((N, M))  # Initialize the cost matrix for assignment

        for i in range(N):
                for j in range(M):
                    cost_matrix[i, j] = self.cost_compute(flattened_particles[i], detections[j], cost_function, frame_width, frame_height)
        
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
                        
        # row_ind is an array which includes indices of particle in flatten 1-D array including all particles of all targets
        # col_ind is an array which includes indices of detections (matched to particles) 
        # matched_particle_set_indices includes the order of particle set in particles, but not real ID of targets 
        # The real target ID should be extracted from "track_ids"

        matched_detection_indices = []
        matched_particle_set_indices = []
        for r, c in zip(row_ind, col_ind):
            particle_index = r          # Particle index in the flattened array
            detection_index = c
            # if cost == 1 => there is no bounding box overlaps => we can set threshold cost < 0.5 to remove low cost matched
            if cost_matrix[particle_index, detection_index] > cost_match_threshold:
                continue

            matched_detection_indices.append(detection_index)
            # Each target have N_PATICLES samples 
            matched_particle_set_indices.append(particle_index // N_PARTICLES)

            # For variable targets with variable numbers of particles => We can modify to deal with different number of particles later
            #matched_particle_set_indices = []
            #cumulative_particles = 0
            #for i in row_ind:
            #    for target_id, target_particles in enumerate(particles):
            #        num_particles = len(target_particles)  # Number of particles for the current target
            #        if cumulative_particles <= i < cumulative_particles + num_particles:
            #            matched_particle_set_indices.append(target_id)
            #            break
            #        cumulative_particles += num_particles

        #print("matched particles", row_ind)
        #print("matched detections", col_ind)
        #print("cost matrix", cost_matrix)
        
        return matched_particle_set_indices, matched_detection_indices'''

    def hungarian_assignment_target_approach(self, particles, detections, confidences, track_ids, track_penalties, cost_function, frame_width, frame_height):
        """
        Solve the data association problem using the Hungarian algorithm, ensuring each target matches maximum one detection.
        
        particles: List of generated particles of targets
        detections: List of current detections 
        confidences: confidences of detections
        track_ids: all target IDs at the preceding time step
        track_penalties: all track penalties of tracks at the preceding time step
        cost_function: String specifying the cost function used
        """
        particle_contribute = 0.6
        penalty_contribute = 0.2
        detection_contribute = 1.0 - particle_contribute - penalty_contribute
        cost_threshold = 0.8        # Must less than 1.0, should belong (0.7 - 1.0)

        N = len(particles)              # Total number of targets
        M = len(detections)             # Total number of detections
        cost_matrix = np.zeros((N, M))  # Initialize the cost matrix for assignment

        for i in range(N):
                target_particles = particles[i]
                tid = track_ids[i]
                for j in range(M):
                    costs = [self.cost_compute(particle, detections[j], cost_function, frame_width, frame_height) for particle in target_particles]
                    particle_match_cost = np.mean(costs)
                    # if particle_match_cost == 1.0 => there is no bounding box overlaps and their distance is futher than the max distance 
                    # we must ignore these kinds of matches
                    if particle_match_cost < cost_threshold:
                        cost_matrix[i, j] = particle_contribute * particle_match_cost + penalty_contribute * track_penalties[tid] + detection_contribute * (1.0 - confidences[j]) 
                    else:
                        cost_matrix[i, j] = 99.9       # Set to a big value, must bigger than 1.0
                    #if track_penalties[tid] > 0:
                    #    print("ADD Penalty to:", tid)

        # Hungarian Assignment for "particle sets" and detections.  
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
                        
        # row_ind is an array which includes indices of "particle sets" in "particles"
        # col_ind is an array which includes indices of detections (matched to particle sets) 
        # matched_particle_set_indices includes the order of particle set (with valid match) in particles, but not real ID of targets 
        # The real target ID should be extracted from "track_ids"
        
        matched_detection_indices = []
        matched_particle_set_indices = []
        for r, c in zip(row_ind, col_ind):
            particle_set_index = r          
            detection_index = c
            if cost_matrix[particle_set_index, detection_index] > 1.0:
                continue

            matched_detection_indices.append(detection_index)
            matched_particle_set_indices.append(particle_set_index)

        #print("matched particles", row_ind)
        #print("matched detections", col_ind)
        #print("cost matrix", cost_matrix)
        
        return matched_particle_set_indices, matched_detection_indices

    ### Velocity regression for a single target (Linear regression)
    def vel_regression(self, state_history, min_frames):
        """
        'state_history': previous states of a target
        'min_frames': the velocity regression is only used if the number of previous frames more than 'min_frames'
        """
        if len(state_history) < min_frames:                 
            return np.zeros_like(state_history[0])
        
        vel = []
        state_series = np.array(state_history)
        t = np.arange(len(state_series))
        for dim in range(state_series.shape[1]):
            #coeffs = np.polyfit(t, state_series[:, dim], deg=2)
            #vel.append(coeffs[0])
            y = state_series[:, dim]
            slope = np.cov(t, y, bias=True)[0,1] / np.var(t)
            vel.append(slope)

        return np.array(vel)


    ### Theil-Sen regression with jump rejection (fixed threshold for all objects)
    def vel_regression2(self, state_history, min_frames, jump_thresh=0.8):
        """
        Robust velocity using Theil-Sen regression, rejecting full-state outliers.

        Args:
            state_history: list of previous states [x, y, w, h]
            min_frames: minimum number of frames to compute velocity
            jump_thresh: L2 norm threshold to consider a frame as a jump/outlier

        Returns:
            np.array of velocities
        """
        if len(state_history) < min_frames:
            return np.zeros_like(state_history[0])

        state_series = np.array(state_history)
        n = len(state_series)
        t = np.arange(n)

        # Step 1: compute frame-to-frame vector differences (full state)
        diffs = np.diff(state_series, axis=0)
        norms = np.linalg.norm(diffs, axis=1)

        # Step 2: identify “good” frames where the vector jump is below threshold
        mask = norms <= jump_thresh
        good_idx = np.where(mask)[0] + 1  # diff[i] = state[i+1]-state[i]
        good_idx = np.insert(good_idx, 0, 0)  # always include first frame

        state_good = state_series[good_idx]
        t_good = t[good_idx]
        n_good = len(t_good)

        # Step 3: compute median-of-slopes (Theil-Sen) per dimension using only good frames
        vel = []
        for dim in range(state_series.shape[1]):
            y = state_good[:, dim]
            slopes = []
            for i in range(n_good - 1):
                for j in range(i + 1, n_good):
                    if t_good[j] != t_good[i]:
                        slopes.append((y[j] - y[i]) / (t_good[j] - t_good[i]))
            if len(slopes) == 0:
                vel.append(0.0)
            else:
                vel.append(np.median(slopes))

        return np.array(vel)
    
    ### Theil-Sen regression with jump rejection (adaptive threshold for different objects)
    def vel_regression2(self, state_history, min_frames, k=0.01):
        """
        Robust velocity using Theil-Sen regression, rejecting full-state outliers,
        with adaptive jump threshold based on object size.

        Args:
            state_history: list of previous states [x, y, w, h]
            min_frames: minimum number of frames to compute velocity
            k: scaling factor for adaptive threshold (fraction of object size)

        Returns:
            np.array of velocities
        """
        if len(state_history) < min_frames:
            return np.zeros_like(state_history[0])

        state_series = np.array(state_history)
        n = len(state_series)
        t = np.arange(n)

        # Step 0: compute adaptive jump threshold based on last observed object size
        w, h = state_series[-1, 2], state_series[-1, 3]
        jump_thresh = k * np.sqrt(w**2 + h**2)

        # Step 1: compute frame-to-frame vector differences (full state)
        diffs = np.diff(state_series, axis=0)
        norms = np.linalg.norm(diffs, axis=1)

        # Step 2: identify “good” frames where the vector jump is below threshold
        mask = norms <= jump_thresh
        good_idx = np.where(mask)[0] + 1  # diff[i] = state[i+1]-state[i]
        good_idx = np.insert(good_idx, 0, 0)  # always include first frame

        state_good = state_series[good_idx]
        t_good = t[good_idx]
        n_good = len(t_good)

        # Step 3: compute median-of-slopes (Theil-Sen) per dimension using only good frames
        vel = []
        for dim in range(state_series.shape[1]):
            y = state_good[:, dim]
            slopes = []
            for i in range(n_good - 1):
                for j in range(i + 1, n_good):
                    if t_good[j] != t_good[i]:
                        slopes.append((y[j] - y[i]) / (t_good[j] - t_good[i]))
            if len(slopes) == 0:
                vel.append(0.0)
            else:
                vel.append(np.median(slopes))

        return np.array(vel)

    ######################################################################################################################################################
    ################################################################# GenTrack Simple ####################################################################

    def GenTrack_Simple(self, current_frame, detections, confidences, classes, targets, track_ids, track_classes, velocities, tracks_lost_count, tracks_age, track_penalties, next_id, particles, track_histories, history_buffer):
        """
        Process a single frame.
        'detections': current detections
        'confidences': confidences of current detections
        'classes': object classes, from detector, if necessary
        'targets': states of targets in the previous frame
        'track_ids': IDs of targets in the previous frame
        'tracks_lost_count': count the number of consecutive losts of tracks until current frame 
        'tracks_age': ages of current tracks
        'velocities': velocities of targets
        'track_penalties': penalties of targets based on their lost history 
        'next_id': the next number to assign to current detections without matches to previous tracks, as new tracks (new IDs)
        'track_classes': types of target objects, if you do not care about object type => then, ignore this 
        'particles': particles of targets at the preceding frame
        'track_histories': includes maximum "history_buffer" number of previous tracks of objects
        Motion noises: position, size, and velocity noises are updated adaptively based on 'w' and 'h' of each target (previous frame)
        Maximum velocities are also based on 'w' and 'h' of each target (previous frame) 
        """
        h_f, w_f = current_frame.shape[:2]

        # Save previous targets for computing velocity for next frame, based on previous states
        previous_targets = np.copy(targets)

        # Full set of particles (particle: [u, v, w, h, du, dv, dw, dh])
        particles = self.particle_generation(targets, velocities, particles, SAMPLING_TYPE)
        # particles[i] is a set of N_PARTICLES samples of target track_ids[i]

        # Data Association
        matched_particle_set_indices, matched_detection_indices = self.hungarian_assignment_target_approach(particles, detections, confidences, track_ids, track_penalties, 'combined', w_f, h_f)
        
        # Process matched tracks and detections (using indices, real IDs will be retrieved from track_ids)
        for i, j in zip(matched_particle_set_indices, matched_detection_indices):
            if i >= len(targets) or j >= len(detections):
                continue

            matched_target_ID = track_ids[i]
            ######################################################
            targets[i] = detections[j]
            ######################################################
            track_classes[i] = classes[j]
            if matched_target_ID in tracks_lost_count:
                tracks_lost_count[matched_target_ID] = 0.0
                tracks_age[matched_target_ID] = 0.0 
                track_penalties[matched_target_ID] = 0.0



            
            ##################################################
            ##### UPDATE TRACK HISTORY FOR STRONG TRACKS #####
            track_histories[matched_target_ID].append(targets[i].copy())
            if len(track_histories[matched_target_ID]) > history_buffer:
                track_histories[matched_target_ID].pop(0)
            ##################################################




        # Process unmatched tracks (using indices, real IDs will be retrieved from track_ids)
        unmatched_particle_set_indices = set(range(len(track_ids))) - set(matched_particle_set_indices)
        for unmatched_set in unmatched_particle_set_indices:
            unmatched_target_ID = track_ids[unmatched_set]


            ##################################################
            ########### OBTAINED TREND-SEED VELOCITY #########
            trend_vel = velocities[unmatched_set][:2]
            
            ## UPDATE STATE OF WARN TRACKS BY TREND_SEED VEL #
            min_vel = 0.005 * np.sqrt(targets[unmatched_set][2]**2 + targets[unmatched_set][3]**2)
            if np.linalg.norm(trend_vel) > min_vel:

                #######################################################################################
                targets[unmatched_set][:2] += trend_vel
                #targets[unmatched_set] += velocities[unmatched_set]
                #######################################################################################

            ###### UPDATE TRACK HISTORY FOR WARN TRACKS ######
            track_histories[unmatched_target_ID].append(targets[unmatched_set].copy())
            if len(track_histories[unmatched_target_ID]) > history_buffer:
                track_histories[unmatched_target_ID].pop(0)
            ##################################################



            # Application-oriented: An entracnce penalty is added when the object is located at the entrance area. You can set custom entrance areas here.
            # Conditions around the borders are just applicable for applications where objects enter and leave the observation area from the borders of images
            _left_cond = (targets[unmatched_set][0] + targets[unmatched_set][2]/2) / w_f
            _right_cond = (targets[unmatched_set][0] - targets[unmatched_set][2]/2) / w_f
            _top_cond = (targets[unmatched_set][1] + targets[unmatched_set][3]/2) / h_f
            _bottom_cond = (targets[unmatched_set][1] - targets[unmatched_set][3]/2) / h_f

            tracks_lost_count[unmatched_target_ID] += 1.0
            if _left_cond < 0.05 or _right_cond > 0.95 or _top_cond < 0.05 or _bottom_cond > 0.95 or np.linalg.norm(np.array(targets[unmatched_set]) - np.array(previous_targets[unmatched_set])) < 1e-3:
                tracks_age[unmatched_target_ID] += 3.0 
                track_penalties[unmatched_target_ID] += MAX_PENALTY * 3.0 / ID_TIMEOUT
            else:
                tracks_age[unmatched_target_ID] += 1.0
                track_penalties[unmatched_target_ID] += MAX_PENALTY * 1.0 / ID_TIMEOUT

        # Increment unmatched track counters and remove expired tracks
        tracks_age = {tid: age for tid, age in tracks_age.items() if age <= ID_TIMEOUT}
        tracks_lost_count = {tid: count for tid, count in tracks_lost_count.items() if tid in tracks_age}
        track_penalties = {tid: penalty for tid, penalty in track_penalties.items() if tid in tracks_age}
        track_histories = {tid: hist_state for tid, hist_state in track_histories.items() if tid in tracks_age}

        # Filter out expired tracks from `track_ids` and `targets`
        valid_indices = [i for i, tid in enumerate(track_ids) if tid in tracks_age]
        track_ids = track_ids[valid_indices]
        targets = targets[valid_indices]
        track_classes = track_classes[valid_indices]
        previous_targets = previous_targets[valid_indices]
        velocities = velocities[valid_indices]
        particles = particles[valid_indices]

        # New track creation
        unmatched_detections = set(range(len(detections))) - set(matched_detection_indices)
        for detection_idx in unmatched_detections:
            if confidences[detection_idx] >= DETECTION_THRESH:
                new_target = detections[detection_idx]
                targets = np.vstack([targets, new_target])
                track_classes = np.append(track_classes, classes[detection_idx])
                previous_targets = np.vstack([previous_targets, new_target])
                tracks_lost_count[next_id] = 0.0
                tracks_age[next_id] = 0.0
                track_penalties[next_id] = 0.0
                track_ids = np.append(track_ids, next_id)
                track_histories[next_id] = [new_target.copy()]
                next_id += 1
                # Particles of new targets will be generated inside particle_generation() in the next frame
            else:
                #print("[Unmatched Detection] Low confidence detection will not be used to create a new track:",detection_idx, confidences[detection_idx])
                pass


        ############################################################################
        ##### Update velocity for the particle generation in the next step
        ##### Simple smoothening using Low Pass Filter
        #updated_velocities = targets - previous_targets
        #updated_velocities[:len(velocities)] = (0.5*updated_velocities[:len(velocities)] + 0.5*velocities)

        ##### Smoothening velocities by using updated "track_histories"
        updated_velocities = np.zeros_like(targets, dtype=float)
        for i, tid in enumerate(track_ids):
            state_history = track_histories[tid]
            trend_vel = self.vel_regression(state_history, history_buffer/3.0)

            #if len(state_history) >=2:
            #    vel_series = [state_history[k] - state_history[k-1] for k in range(1, len(state_history))]
            #    temporal_weights = np.linspace(1, len(vel_series), num=len(vel_series))
            #    temporal_weights /= np.sum(temporal_weights)
            #    trend_vel = np.sum([weight * vel for weight, vel in zip(temporal_weights, vel_series)], axis=0)
            #else:
            #    trend_vel = np.zeros_like(targets[i], dtype=float)
            
            updated_velocities[i] = trend_vel

        # Plus Low Pass Filter
        trend_gain = 0.5
        updated_velocities[:len(velocities)] = trend_gain * updated_velocities[:len(velocities)] + (1.0 - trend_gain) * velocities    

        #print("tracks_lost_count:", tracks_lost_count)
        #print("track_penalties:", track_penalties)
        #print("valid tracks:",valid_indices)
        #print("track ids", track_ids)
        #print("=============================")
        
        return targets, track_ids, track_classes, tracks_lost_count, tracks_age, track_penalties, next_id, updated_velocities, particles, track_histories

    ################################################################ GenTrack Strengthen #################################################################

    def GenTrack_Strengthen(self, current_frame, detections, confidences, classes,  previous_frame, targets, track_ids, track_classes, velocities, tracks_lost_count, tracks_age, track_penalties, next_id, particles, track_histories, history_buffer):
        """
        Process a single frame.
        'current_frame' and 'previous_frame': image frames at the preceding and current time steps, respectively
        'detections': current detections
        'confidences': confidences of current detections
        'classes': object classes, from detector, if necessary
        'targets': states of targets in the previous frame
        'velocities': velocities of targets
        'track_ids': IDs of targets in the previous frame
        'tracks_lost_count': count the number of consecutive losts of tracks until current frame
        'tracks_age': ages of current tracks
        'track_penalties': penalties of targets based on their lost history  
        'next_id': the next number to assign to current detections without matches to previous tracks, as new tracks (new IDs)
        'track_classes': types of target objects, if you do not care about object type => then, ignore this
        'particles': particles of targets at the preceding frame
        track_histories': includes maximum "history_buffer" number of previous tracks of objects
        Motion noises: position, size, and velocity noises are updated adaptively based on 'w' and 'h' of each target (previous frame)
        Maximum velocities are also based on 'w' and 'h' of each target (previous frame) 
        """
        h_f, w_f = current_frame.shape[:2]
        # Save previous targets for computing velocity for next frame, based on previous states
        previous_targets = np.copy(targets)

        # Full set of particles (particle: [u, v, w, h, du, dv, dw, dh])
        initial_particles = self.particle_generation(targets, velocities, particles, SAMPLING_TYPE)
        # particles[i] is a set of N_PARTICLES samples of target track_ids[i]

        particles, best_particles4targets = self.individual_PSO_particles(targets, previous_frame, initial_particles, current_frame, num_iterations = MAX_EPOCHS, fitness_threshold = PSO_FITNESS,  _resample = RESAMPLE, _resample_thres = RESAMPLE_THRESH)

        # Data Association
        matched_particle_set_indices, matched_detection_indices = self.hungarian_assignment_target_approach(particles, detections, confidences, track_ids, track_penalties, 'combined', w_f, h_f)
        
        # Process matched tracks and detections (using indices, real IDs will be retrieved from track_ids)
        for i, j in zip(matched_particle_set_indices, matched_detection_indices):
            if i >= len(targets) or j >= len(detections):
                continue

            matched_target_ID = track_ids[i]

            #if matched_target_ID == 16:
            #    print("History similarity of the best fitness particle of matched ID %d: %f"%(matched_target_ID, best_particles4targets[i]['his_sim']))

            ######################################################
            targets[i] = detections[j]
            ######################################################

            track_classes[i] = classes[j]
            if matched_target_ID in tracks_lost_count:
                tracks_lost_count[matched_target_ID] = 0.0
                tracks_age[matched_target_ID] = 0.0
                track_penalties[matched_target_ID] = 0.0 



            ##################################################
            ##### UPDATE TRACK HISTORY FOR STRONG TRACKS #####
            track_histories[matched_target_ID].append(targets[i].copy())
            if len(track_histories[matched_target_ID]) > history_buffer:
                track_histories[matched_target_ID].pop(0)
            ##################################################



        # Process unmatched tracks (using indices, real IDs will be retrieved from track_ids)
        unmatched_particle_set_indices = set(range(len(track_ids))) - set(matched_particle_set_indices)
        for unmatched_set in unmatched_particle_set_indices:

            unmatched_target_ID = track_ids[unmatched_set]

            # Update the state of unmatched track by its PSO global best
            global_best = best_particles4targets[unmatched_set]['position']
            targets[unmatched_set] = np.array(global_best[:4], dtype=int)

            #if unmatched_target_ID == 16:
            #    print("History similarity of the best fitness particle of unmatched ID %d: %f"%(unmatched_target_ID, best_particles4targets[unmatched_set]['his_sim']))

            ##################################################
            ########### OBTAINED TREND-SEED VELOCITY #########
            trend_vel = velocities[unmatched_set][:2]
            
            ## UPDATE STATE OF WARN TRACKS BY TREND_SEED VEL #
            min_vel = 0.005 * np.sqrt(targets[unmatched_set][2]**2 + targets[unmatched_set][3]**2)
            if np.linalg.norm(trend_vel) > min_vel:
                #######################################################################################
                targets[unmatched_set][:2] += trend_vel
                #######################################################################################

            ###### UPDATE TRACK HISTORY FOR WARN TRACKS ######
            
            track_histories[unmatched_target_ID].append(targets[unmatched_set].copy())
            if len(track_histories[unmatched_target_ID]) > history_buffer:
                track_histories[unmatched_target_ID].pop(0)
            ##################################################

            _dynamic_penalty = 0.0
            if np.linalg.norm(np.array(targets[unmatched_set]) - np.array(previous_targets[unmatched_set])) < 1e-3:
                _dynamic_penalty = 1.0 - TRACK_RECOVERY

            # Application-oriented: An entracnce penalty is added when the object is located at the entrance area. You can set custom entrance areas here.
            # Conditions around the borders are just applicable for applications where objects enter and leave the observation area from the borders of images
            _entrance_penalty = 0.0
            _left_cond = (targets[unmatched_set][0] + targets[unmatched_set][2]/2) / w_f
            _right_cond = (targets[unmatched_set][0] - targets[unmatched_set][2]/2) / w_f
            _top_cond = (targets[unmatched_set][1] + targets[unmatched_set][3]/2) / h_f
            _bottom_cond = (targets[unmatched_set][1] - targets[unmatched_set][3]/2) / h_f

            if _left_cond < 0.05:
                _entrance_penalty = (1.0 - _left_cond) * 0.1
                if _right_cond < 0.001:
                    _entrance_penalty = 2.0 * _entrance_penalty
            elif _right_cond > 0.95:
                _entrance_penalty = _right_cond * 0.1
                if _left_cond > 0.999:
                    _entrance_penalty = 2.0 * _entrance_penalty
            elif _top_cond < 0.05:
                _entrance_penalty = (1.0 - _top_cond) * 0.1
                if _bottom_cond < 0.001:
                    _entrance_penalty = 2.0 * _entrance_penalty
            elif _bottom_cond > 0.95:
                _entrance_penalty = _bottom_cond * 0.1
                if _top_cond > 0.999:
                    _entrance_penalty = 2.0 * _entrance_penalty

            #print("Unmatched ID", track_ids[unmatched_set])
            #print("Global best:", global_best, best_particles4targets[unmatched_set]['pre_match'])







            tracks_lost_count[unmatched_target_ID] += 1.0
            decay_sigma = ID_TIMEOUT / 3.0
            decay_acceleration = 1.0 - np.exp(-(tracks_lost_count[unmatched_target_ID]**2)/(2.0 * decay_sigma**2))
            lost_cost = 1.0 - best_particles4targets[unmatched_set]['his_sim'] + _entrance_penalty  #+  _dynamic_penalty # - best_particles4targets[unmatched_set]['pre_match'] 
            tracks_age[unmatched_target_ID] += decay_acceleration * lost_cost * ID_TIMEOUT

            track_penalties[unmatched_target_ID] += decay_acceleration * lost_cost

            #if unmatched_target_ID == 16:
            #    print("Track lost count of 16:", decay_sigma, decay_acceleration, lost_cost, tracks_lost_count[unmatched_target_ID], tracks_age[unmatched_target_ID])

            #print("Value", best_particles4targets[unmatched_set]['pre_match'])
            ################################################################### Still need these ????
            if tracks_lost_count[unmatched_target_ID] < 0.0:
                tracks_lost_count[unmatched_target_ID] = 0.0
                tracks_age[unmatched_target_ID] = 0.0

            if track_penalties[unmatched_target_ID] > MAX_PENALTY:
                track_penalties[unmatched_target_ID] = MAX_PENALTY
            elif track_penalties[unmatched_target_ID] < 0.0:
                track_penalties[unmatched_target_ID] = 0.0








        # Increment unmatched track counters and remove expired tracks
        tracks_age = {tid: age for tid, age in tracks_age.items() if age <= ID_TIMEOUT}
        tracks_lost_count = {tid: count for tid, count in tracks_lost_count.items() if tid in tracks_age}
        track_penalties = {tid: penalty for tid, penalty in track_penalties.items() if tid in tracks_age}
        track_histories = {tid: hist_state for tid, hist_state in track_histories.items() if tid in tracks_age}

        # Filter out expired tracks from `track_ids` and `targets`
        valid_indices = [i for i, tid in enumerate(track_ids) if tid in tracks_age]
        track_ids = track_ids[valid_indices]
        targets = targets[valid_indices]
        track_classes = track_classes[valid_indices]
        previous_targets = previous_targets[valid_indices]
        velocities = velocities[valid_indices]
        particles = particles[valid_indices]

        # New track creation
        unmatched_detections = set(range(len(detections))) - set(matched_detection_indices)
        for detection_idx in unmatched_detections:
            if confidences[detection_idx] >= DETECTION_THRESH:
                new_target = detections[detection_idx]
                targets = np.vstack([targets, new_target])
                track_classes = np.append(track_classes, classes[detection_idx])
                previous_targets = np.vstack([previous_targets, new_target])
                tracks_lost_count[next_id] = 0.0
                tracks_age[next_id] = 0.0
                track_penalties[next_id] = 0.0
                track_ids = np.append(track_ids, next_id)
                track_histories[next_id] = [new_target.copy()]
                next_id += 1
                # Particles of new targets will be generated inside particle_generation() in the next frame
            else:
                #print("[Unmatched Detection] Low confidence detection will not be used to create a new track:",detection_idx, confidences[detection_idx])
                pass

        ############################################################################
        ##### Update velocity for the particle generation in the next step
        ##### Simple smoothening using Low Pass Filter
        #updated_velocities = targets - previous_targets
        #updated_velocities[:len(velocities)] = (0.5*updated_velocities[:len(velocities)] + 0.5*velocities)

        ##### Smoothening velocities by using updated "track_histories"
        updated_velocities = np.zeros_like(targets, dtype=float)
        for i, tid in enumerate(track_ids):
            state_history = track_histories[tid]
            trend_vel = self.vel_regression(state_history, history_buffer/3.0)

            #if len(state_history) >=2:
            #    vel_series = [state_history[k] - state_history[k-1] for k in range(1, len(state_history))]
            #    temporal_weights = np.linspace(1, len(vel_series), num=len(vel_series))
            #    temporal_weights /= np.sum(temporal_weights)
            #    trend_vel = np.sum([weight * vel for weight, vel in zip(temporal_weights, vel_series)], axis=0)
            #else:
            #    trend_vel = np.zeros_like(targets[i], dtype=float)
            
            updated_velocities[i] = trend_vel

        # Plus Low Pass Filter
        trend_gain = 0.5
        updated_velocities[:len(velocities)] = trend_gain * updated_velocities[:len(velocities)] + (1.0 - trend_gain) * velocities    


        #print("tracks_lost_count:", tracks_lost_count)
        #print("track_penalties:", track_penalties)
        #print("valid tracks:",valid_indices)
        #print("track ids", track_ids)
        #print("=============================")
        
        return targets, track_ids, track_classes, tracks_lost_count, tracks_age, track_penalties, next_id, updated_velocities, particles, track_histories

    ################################################################## GenTrack Super ####################################################################

    def GenTrack_Super(self, current_frame, detections, confidences, classes, previous_frame, targets, track_ids, track_classes, velocities, tracks_lost_count, tracks_age, track_penalties, next_id, particles, track_histories, history_buffer):
        """
        Process a single frame.
        'current_frame' and 'previous_frame': image frames at the preceding and current time steps, respectively
        'detections': current detections
        'confidences': confidences of current detections
        'classes': object classes, from detector, if necessary
        'targets': states of targets in the previous frame
        'velocities': velocities of targets
        'track_ids': IDs of targets in the previous frame
        'tracks_lost_count': count the number of consecutive losts of tracks until current frame
        'tracks_age': ages of current tracks
        'track_penalties': penalties of targets based on their lost history  
        'next_id': the next number to assign to current detections without matches to previous tracks, as new tracks (new IDs)
        'track_classes': types of target objects, if you do not care about object type => then, ignore this
        'particles': particles of targets at the preceding frame
        'track_histories': includes maximum "history_buffer" number of previous tracks of objects
        Motion noises: position, size, and velocity noises are updated adaptively based on 'w' and 'h' of each target (previous frame)
        Maximum velocities are also based on 'w' and 'h' of each target (previous frame) 
        """
        lamda_social = 0.2 # Represent the social contribution to update warn tracks
        h_f, w_f = current_frame.shape[:2]

        # Save previous targets for computing velocity for next frame, based on previous states
        previous_targets = np.copy(targets)

        # Full set of particles (particle: [u, v, w, h, du, dv, dw, dh])
        initial_particles = self.particle_generation(targets, velocities, particles, SAMPLING_TYPE)
        # particles[i] is a set of N_PARTICLES samples of target track_ids[i]

        particles, best_particles4targets, neighbors = self.social_PSO_particles(targets, velocities, previous_frame, initial_particles, current_frame, num_iterations = MAX_EPOCHS, fitness_threshold = PSO_FITNESS, _resample = RESAMPLE, _resample_thres = RESAMPLE_THRESH)

        # Data Association
        matched_particle_set_indices, matched_detection_indices = self.hungarian_assignment_target_approach(particles, detections, confidences, track_ids, track_penalties, 'combined', w_f, h_f)
        
        # Process matched tracks and detections (using indices, real IDs will be retrieved from track_ids)
        for i, j in zip(matched_particle_set_indices, matched_detection_indices):
            if i >= len(targets) or j >= len(detections):
                continue

            matched_target_ID = track_ids[i]
            #print("matched track ID:",matched_target_ID)



            ######################################################
            targets[i] = detections[j]
            ######################################################
            ### Almost same as targets[i] = detections[j], maybe the center is fluctuated itself
            #prev_state = targets[i]
            #targets[i][:2] = detections[j][:2]
            #targets[i][2] = (prev_state[2] + detections[j][2]) / 2
            #targets[i][3] = (prev_state[3] + detections[j][3]) / 2
            ######################################################



            track_classes[i] = classes[j]
            if matched_target_ID in tracks_lost_count:
                tracks_lost_count[matched_target_ID] = 0.0
                tracks_age[matched_target_ID] = 0.0
                track_penalties[matched_target_ID] = 0.0 


            ##################################################
            ##### UPDATE TRACK HISTORY FOR STRONG TRACKS #####
            track_histories[matched_target_ID].append(targets[i].copy())
            if len(track_histories[matched_target_ID]) > history_buffer:
                track_histories[matched_target_ID].pop(0)
            ##################################################

        # Process unmatched tracks (using indices, real IDs will be retrieved from track_ids)
        unmatched_particle_set_indices = set(range(len(track_ids))) - set(matched_particle_set_indices)
        #print("Matches:", matched_particle_set_indices)
        #print("Unmatches:", unmatched_particle_set_indices)
        for unmatched_set in unmatched_particle_set_indices:

            unmatched_target_ID = track_ids[unmatched_set]

            # Update the state of unmatched track by its PSO global best
            global_best = best_particles4targets[unmatched_set]['position']
            targets[unmatched_set] = np.array(global_best[:4], dtype=int)

            if track_ids[unmatched_set] == 28:
                print("History similarity of the best fitness particle of ID %d: %f"%(track_ids[unmatched_set], best_particles4targets[unmatched_set]['his_sim']))



            ##################################################
            ########### OBTAINED TREND-SEED VELOCITY #########
            trend_vel = velocities[unmatched_set][:2]
            
            ## UPDATE STATE OF WARN TRACKS BY TREND_SEED VEL #
            min_vel = 0.005 * np.sqrt(targets[unmatched_set][2]**2 + targets[unmatched_set][3]**2)
            if np.linalg.norm(trend_vel) > min_vel:

                #######################################################################################
                targets[unmatched_set][:2] += trend_vel
                #targets[unmatched_set] += velocities[unmatched_set]
                #######################################################################################

            ###### UPDATE TRACK HISTORY FOR WARN TRACKS ######
            track_histories[unmatched_target_ID].append(targets[unmatched_set].copy())
            if len(track_histories[unmatched_target_ID]) > history_buffer:
                track_histories[unmatched_target_ID].pop(0)
            ##################################################



            _dynamic_penalty = 0.0
            if np.linalg.norm(np.array(targets[unmatched_set]) - np.array(previous_targets[unmatched_set])) < 1e-3:
                _dynamic_penalty = 0.1


            # Application-oriented: An entracnce penalty is added when the object is located at the entrance area. You can set custom entrance areas here.
            # Conditions around the borders are just applicable for applications where objects enter and leave the observation area from the borders of images
            _entrance_penalty = 0.0
            _left_cond = (targets[unmatched_set][0] + targets[unmatched_set][2]/2) / w_f
            _right_cond = (targets[unmatched_set][0] - targets[unmatched_set][2]/2) / w_f
            _top_cond = (targets[unmatched_set][1] + targets[unmatched_set][3]/2) / h_f
            _bottom_cond = (targets[unmatched_set][1] - targets[unmatched_set][3]/2) / h_f

            if _left_cond < 0.05:
                _entrance_penalty = (1.0 - _left_cond) * 0.1
                if _right_cond < 0.001:
                    _entrance_penalty = 2.0 * _entrance_penalty
            elif _right_cond > 0.95:
                _entrance_penalty = _right_cond * 0.1
                if _left_cond > 0.999:
                    _entrance_penalty = 2.0 * _entrance_penalty
            elif _top_cond < 0.05:
                _entrance_penalty = (1.0 - _top_cond) * 0.1
                if _bottom_cond < 0.001:
                    _entrance_penalty = 2.0 * _entrance_penalty
            elif _bottom_cond > 0.95:
                _entrance_penalty = _bottom_cond * 0.1
                if _top_cond > 0.999:
                    _entrance_penalty = 2.0 * _entrance_penalty


            # Social contributions to update warn track state
            if len(neighbors[unmatched_set]) < 1 and _entrance_penalty == 0:
                neighbors[unmatched_set] = self.find_neighbors(unmatched_set, targets, search_type = 'extended', range_type = 'square')

            if len(neighbors[unmatched_set]) > 0 and _entrance_penalty == 0:
                predicted_neighbors = []
                vel_neighbors = []
                neighbor_pre_state = []

                #neighbors_ids = []

                for idx in neighbors[unmatched_set]:
                    if idx in matched_particle_set_indices:
                        neighbor = targets[idx]
                    #elif idx in unmatched_particle_set_indices:
                    #    neighbor_global_best = best_particles4targets[idx]['position']
                    #    neighbor = np.array(neighbor_global_best[:4], dtype=int)
                    else:
                        neighbor = previous_targets[idx]
                    predicted_neighbors.append(neighbor)
                    vel_neighbors.append(velocities[idx])
                    neighbor_pre_state.append(previous_targets[idx])

                    #neighbors_ids.append(track_ids[idx])

                predicted_neighbors = np.array(predicted_neighbors)
                vel_neighbors = np.array(vel_neighbors)
                neighbor_pre_state = np.array(neighbor_pre_state)
                mean_neighbor_state = np.median(predicted_neighbors, axis=0)
                delta_pos = mean_neighbor_state[:2] - targets[unmatched_set][:2]
                #print("Additional update ... ")
                min_vel = 0.3 * np.sqrt(targets[unmatched_set][2] * targets[unmatched_set][2] + targets[unmatched_set][3] * targets[unmatched_set][3])

                mean_neighbor_velocity = np.median(vel_neighbors[:, :2], axis=0)  # Uniquely consider velocity of center
                norm_vel_neighbor = np.linalg.norm(mean_neighbor_velocity) 
                norm_vel_target = np.linalg.norm(velocities[unmatched_set][:2])
                direction_aligned = 1000
                if norm_vel_neighbor > 1e-3 and norm_vel_target > 1e-3:
                    cos_sim = np.dot(velocities[unmatched_set][:2], mean_neighbor_velocity) / (norm_vel_target * norm_vel_neighbor)
                    #angle = np.arccos(np.clip(cos_sim, -1.0, 1.0))
                    #if angle < np.deg2rad(30): direction_aligned = 1
                    #elif angle > np.deg2rad(170): direction_aligned = -1 
                    if cos_sim > 0.8: direction_aligned = 1
                    elif cos_sim < -0.8: direction_aligned = -1
                    elif abs(cos_sim) < 0.1: direction_aligned = 0

                if direction_aligned == 1:
                    mean_neighbor_prev = np.median(neighbor_pre_state, axis=0)
                    move_step = mean_neighbor_state - mean_neighbor_prev
                    #targets[unmatched_set] += move_step
                    targets[unmatched_set][:2] += move_step[:2]
                    #targets[unmatched_set][2:] += lamda_social * move_step[2:] * np.linalg.norm(targets[unmatched_set][2:]) / np.linalg.norm(mean_neighbor_prev[2:])
                elif direction_aligned == -1:
                    velocity_unit = velocities[unmatched_set][:2] / norm_vel_target
                    projected_vel = np.dot(delta_pos, velocity_unit) * velocity_unit
                    targets[unmatched_set][:2] += lamda_social * projected_vel
                    delta_size = mean_neighbor_state[2:] - targets[unmatched_set][2:]
                    targets[unmatched_set][2:] += lamda_social * lamda_social * delta_size
                elif direction_aligned == 0:
                    velocity_unit = velocities[unmatched_set][:2] / norm_vel_target
                    projected_vel = np.dot(delta_pos, velocity_unit) * velocity_unit
                    targets[unmatched_set][:2] -= lamda_social * lamda_social * projected_vel
                    delta_size = mean_neighbor_state[2:] - targets[unmatched_set][2:]
                    targets[unmatched_set][2:] -= lamda_social * lamda_social * lamda_social * delta_size
                elif norm_vel_target > min_vel:
                    velocity_unit = velocities[unmatched_set][:2] / norm_vel_target
                    projected_vel = np.dot(delta_pos, velocity_unit) * velocity_unit
                    targets[unmatched_set][:2] += projected_vel
                    # Update size (w, h)
                    delta_size = mean_neighbor_state[2:] - targets[unmatched_set][2:]
                    targets[unmatched_set][2:] += lamda_social * delta_size



            #print("Unmatched ID", track_ids[unmatched_set])
            #print("Global best:", global_best, best_particles4targets[unmatched_set]['pre_match'])

            tracks_lost_count[unmatched_target_ID] += 1.0
            if _entrance_penalty > 0.0:
                tracks_age[unmatched_target_ID] += 3.0 * int(np.sign(TRACK_RECOVERY - best_particles4targets[unmatched_set]['pre_match'] + _entrance_penalty))
                #print("increase",int(np.sign(TRACK_RECOVERY - best_particles4targets[unmatched_set]['pre_match'] + _entrance_penalty)))
            else:
                tracks_age[unmatched_target_ID] += 1.0 * int(np.sign(TRACK_RECOVERY - best_particles4targets[unmatched_set]['pre_match'] + _dynamic_penalty))
                #print("increase",int(np.sign(TRACK_RECOVERY - best_particles4targets[unmatched_set]['pre_match'] + _dynamic_penalty)))


            fitness_cost = MAX_PENALTY * (1.0 - best_particles4targets[unmatched_set]['fitness'])
            current_penalty = (MAX_PENALTY + fitness_cost) * 1.0/ID_TIMEOUT
            track_penalties[unmatched_target_ID] += current_penalty * np.sign(TRACK_RECOVERY - best_particles4targets[unmatched_set]['pre_match'] + _dynamic_penalty)
            #print("Value", best_particles4targets[unmatched_set]['pre_match'])
            if tracks_lost_count[unmatched_target_ID] < 0.0:
                tracks_lost_count[unmatched_target_ID] = 0.0
                tracks_age[unmatched_target_ID] = 0.0

            if track_penalties[unmatched_target_ID] > MAX_PENALTY:
                track_penalties[unmatched_target_ID] = MAX_PENALTY
            elif track_penalties[unmatched_target_ID] < 0.0:
                track_penalties[unmatched_target_ID] = 0.0
                

        # Increment unmatched track counters and remove expired tracks
        tracks_age = {tid: age for tid, age in tracks_age.items() if age <= ID_TIMEOUT}
        tracks_lost_count = {tid: count for tid, count in tracks_lost_count.items() if tid in tracks_age}
        track_penalties = {tid: penalty for tid, penalty in track_penalties.items() if tid in tracks_age}
        track_histories = {tid: hist_state for tid, hist_state in track_histories.items() if tid in tracks_age}

        # Filter out expired tracks from `track_ids` and `targets`
        valid_indices = [i for i, tid in enumerate(track_ids) if tid in tracks_age]
        track_ids = track_ids[valid_indices]
        targets = targets[valid_indices]
        track_classes = track_classes[valid_indices]
        previous_targets = previous_targets[valid_indices]
        velocities = velocities[valid_indices]
        particles = particles[valid_indices]

        # New track creation
        unmatched_detections = set(range(len(detections))) - set(matched_detection_indices)
        for detection_idx in unmatched_detections:
            if confidences[detection_idx] >= DETECTION_THRESH:
                new_target = detections[detection_idx]
                targets = np.vstack([targets, new_target])
                #print("New class", classes[detection_idx])
                #print("Track class", track_classes)
                track_classes = np.append(track_classes, classes[detection_idx])
                previous_targets = np.vstack([previous_targets, new_target])
                tracks_lost_count[next_id] = 0.0
                tracks_age[next_id] = 0.0
                track_penalties[next_id] = 0.0
                track_ids = np.append(track_ids, next_id)
                track_histories[next_id] = [new_target.copy()]
                next_id += 1
                # Particles of new targets will be generated inside particle_generation() in the next frame
            else:
                #print("[Unmatched Detection] Low confidence detection will not be used to create a new track:",detection_idx, confidences[detection_idx])
                pass

        ############################################################################
        ##### Update velocity for the particle generation in the next step
        ##### Simple smoothening using Low Pass Filter
        #updated_velocities = targets - previous_targets
        #updated_velocities[:len(velocities)] = (0.5*updated_velocities[:len(velocities)] + 0.5*velocities)

        ##### Smoothening velocities by using updated "track_histories"
        updated_velocities = np.zeros_like(targets, dtype=float)
        for i, tid in enumerate(track_ids):
            state_history = track_histories[tid]
            trend_vel = self.vel_regression(state_history, history_buffer/3.0)

            #if len(state_history) >=2:
            #    vel_series = [state_history[k] - state_history[k-1] for k in range(1, len(state_history))]
            #    temporal_weights = np.linspace(1, len(vel_series), num=len(vel_series))
            #    temporal_weights /= np.sum(temporal_weights)
            #    trend_vel = np.sum([weight * vel for weight, vel in zip(temporal_weights, vel_series)], axis=0)
            #else:
            #    trend_vel = np.zeros_like(targets[i], dtype=float)
            
            updated_velocities[i] = trend_vel

        # Plus Low Pass Filter
        trend_gain = 0.5
        updated_velocities[:len(velocities)] = trend_gain * updated_velocities[:len(velocities)] + (1.0 - trend_gain) * velocities    


        #print("tracks_lost_count:", tracks_lost_count)
        #print("track_penalties:", track_penalties)
        #print("valid tracks:",valid_indices)
        #print("track ids", track_ids)
        #print("=============================")
        
        return targets, track_ids, track_classes, tracks_lost_count, tracks_age, track_penalties, next_id, updated_velocities, particles, track_histories

    ################################################################## GenTrack Update ###################################################################
    def updates(self, current_frame, detections, confidences, classes):
        """
        Process the current frame.
        current_frame: the image at the current time step
        detections: current detections, obtained from detector
        confidences: confidences of detections, obtained from detector
        classes: classes of objects, obtained from detector
        """

        frame_viz = current_frame.copy()
        if len(self.targets) < 1 and self.next_id == 0:
            # Initialize tracking. If there is no targets, just wait until targets are initialized.
            self.targets = np.copy(detections)
            #print("Track", self.targets)
            self.track_classes = classes
            valid_indices = [i for i in range(len(detections)) if confidences[i] > DETECTION_THRESH]
            self.targets = self.targets[valid_indices]
            self.track_classes = self.track_classes[valid_indices]
            #print("Track", self.targets)

            # The ID number will be started from 1, but not 0
            self.track_ids = np.arange(1, len(self.targets) + 1)
            self.next_id = len(self.track_ids) + 1

            #print("Current IDs:",self.track_ids)
            #print("Next ID:",self.next_id)

            # All unmatched tracks are remained in "self.targets" and "self.track_ids" for matching, until they are removed
            self.tracks_lost_count = {tid: 0.0 for tid in self.track_ids}
            self.tracks_age = {tid: 0.0 for tid in self.track_ids} 
            self.track_penalties = {tid: 0.0 for tid in self.track_ids}
            self.track_histories = {tid: [state.copy()] for tid, state in zip(self.track_ids, self.targets)}  
            # Compute velocity based on previous states (state[k] - state[k-1]), use for k+1
            self.velocities = self.targets - self.targets
            #print("Previous velocities", self.velocities)
            self.previous_frame = current_frame
            self.particles = self.particle_generation(self.targets, self.velocities, self.particles, sampling_type='target')
            #print(self.targets)
            #print(self.particles)
        else:
            if self.level == 'Simple':
                self.targets, self.track_ids, self.track_classes, self.tracks_lost_count, self.tracks_age, self.track_penalties, self.next_id, self.velocities, self.particles, self.track_histories = self.GenTrack_Simple(current_frame, detections, confidences, classes, self.targets, self.track_ids, self.track_classes, self.velocities, self.tracks_lost_count, self.tracks_age, self.track_penalties, self.next_id, self.particles, self.track_histories, HIST_BUFFER)
            elif self.level == 'Strengthen':
                self.targets, self.track_ids, self.track_classes, self.tracks_lost_count, self.tracks_age, self.track_penalties, self.next_id, self.velocities, self.particles, self.track_histories = self.GenTrack_Strengthen(current_frame, detections, confidences, classes, self.previous_frame, self.targets, self.track_ids, self.track_classes, self.velocities, self.tracks_lost_count, self.tracks_age, self.track_penalties, self.next_id, self.particles, self.track_histories, HIST_BUFFER)
                self.previous_frame = current_frame
            elif self.level == 'Super':
                self.targets, self.track_ids, self.track_classes, self.tracks_lost_count, self.tracks_age, self.track_penalties, self.next_id, self.velocities, self.particles, self.track_histories = self.GenTrack_Super(current_frame, detections, confidences, classes, self.previous_frame, self.targets, self.track_ids, self.track_classes, self.velocities, self.tracks_lost_count, self.tracks_age, self.track_penalties, self.next_id, self.particles, self.track_histories, HIST_BUFFER)
                self.previous_frame = current_frame
            else:
                print("Please check again the name of tracker ... ")

            #print("Current IDs:",self.track_ids)
            #print("Next ID:",self.next_id)
            #print("Previous velocities", self.velocities)
            #print(self.particles)

            #self.velPlot.update(self.track_ids, self.velocities)

        #particle_visualization(frame_viz, self.particles, DIMS)
        detection_visualization(frame_viz, detections, confidences)
        tracking_visualization(frame_viz, self.targets, self.track_ids, self.track_classes, DIMS)
        warn_tracks_visualization(frame_viz, self.tracks_lost_count, self.targets, self.track_ids, DIMS)

        return self.targets, self.track_ids, self.track_classes, frame_viz

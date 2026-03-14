import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- EMBEDDED MOVIE DATASET ---
movies_data = [
    {"title": "The Shawshank Redemption", "genres": "Drama", "description": "Two imprisoned men bond over a number of years finding solace and eventual redemption through acts of common decency."},
    {"title": "The Godfather", "genres": "Crime Drama", "description": "The aging patriarch of an organized crime dynasty transfers control of his clandestine empire to his reluctant youngest son."},
    {"title": "The Dark Knight", "genres": "Action Crime Drama Thriller", "description": "When the menace known as the Joker wreaks havoc on Gotham the caped crusader must confront one of the greatest psychological tests."},
    {"title": "Pulp Fiction", "genres": "Crime Drama", "description": "The lives of two mob hitmen a boxer a gangster and his wife intertwine in four tales of violence and redemption."},
    {"title": "Forrest Gump", "genres": "Drama Romance Comedy", "description": "The presidencies of Kennedy and Johnson the Vietnam war and other historical events unfold from the perspective of a slow witted but kind hearted man."},
    {"title": "Inception", "genres": "Action Sci-Fi Thriller", "description": "A thief who steals corporate secrets through dream sharing technology is given the task of planting an idea into the mind of a CEO."},
    {"title": "The Matrix", "genres": "Action Sci-Fi", "description": "A computer hacker discovers the stunning truth about reality and his role in the war against its controllers."},
    {"title": "Interstellar", "genres": "Adventure Drama Sci-Fi", "description": "A team of explorers travel through a wormhole in space in an attempt to ensure the survival of humanity."},
    {"title": "Fight Club", "genres": "Drama", "description": "An insomniac office worker and a devil may care soap maker form an underground fight club that evolves into much more."},
    {"title": "Goodfellas", "genres": "Biography Crime Drama", "description": "The story of Henry Hill and his life in the mob covering his relationship with his wife and his mob partners."},
    {"title": "The Lord of the Rings: The Fellowship of the Ring", "genres": "Action Adventure Drama Fantasy", "description": "A meek hobbit from the Shire and eight companions set out on a journey to destroy the powerful One Ring and save Middle-earth."},
    {"title": "Star Wars: Episode IV - A New Hope", "genres": "Action Adventure Fantasy Sci-Fi", "description": "A farm boy joins rebels to save a princess from an evil empire in a galaxy far far away using a mystical force."},
    {"title": "The Silence of the Lambs", "genres": "Crime Drama Thriller", "description": "A young FBI cadet must receive the help of an incarcerated and manipulative cannibal killer to catch another serial killer."},
    {"title": "Schindler's List", "genres": "Biography Drama History", "description": "In German occupied Poland during World War II industrialist Oskar Schindler becomes concerned for his Jewish workforce."},
    {"title": "Saving Private Ryan", "genres": "Drama War", "description": "Following the Normandy landings a group of soldiers go behind enemy lines to retrieve a paratrooper whose brothers have been killed."},
    {"title": "The Green Mile", "genres": "Crime Drama Fantasy", "description": "The lives of guards on death row are affected by one of their charges a gentle giant with a mysterious gift."},
    {"title": "Gladiator", "genres": "Action Adventure Drama", "description": "A former Roman general sets out to exact vengeance against the corrupt emperor who murdered his family and sent him into slavery."},
    {"title": "Titanic", "genres": "Drama Romance", "description": "A seventeen year old aristocrat falls in love with a kind but poor artist aboard the luxurious ill fated ship."},
    {"title": "Jurassic Park", "genres": "Action Adventure Sci-Fi", "description": "A theme park showcasing genetically recreated dinosaurs turns into a nightmare when the creatures break free."},
    {"title": "The Avengers", "genres": "Action Adventure Sci-Fi", "description": "Earth mightiest heroes must come together to stop an alien army led by the mischievous Loki from enslaving humanity."},
    {"title": "Iron Man", "genres": "Action Adventure Sci-Fi", "description": "A billionaire industrialist and genius inventor is kidnapped and forced to build a devastating weapon but instead builds a suit of armor."},
    {"title": "Spider-Man: Into the Spider-Verse", "genres": "Animation Action Adventure", "description": "Teen Miles Morales becomes the Spider-Man of his reality and crosses paths with counterparts from other dimensions."},
    {"title": "Black Panther", "genres": "Action Adventure Sci-Fi", "description": "The king of a hidden African nation must step forward to lead his people and confront a challenger to the throne."},
    {"title": "The Lion King", "genres": "Animation Adventure Drama", "description": "A young lion prince flees his kingdom only to learn the true meaning of responsibility and bravery."},
    {"title": "Finding Nemo", "genres": "Animation Adventure Comedy", "description": "After his son is captured in the Great Barrier Reef a timid clownfish sets out on a journey to bring him home."},
    {"title": "Toy Story", "genres": "Animation Adventure Comedy", "description": "A cowboy doll is threatened by the arrival of a new spaceman action figure and must learn to work together."},
    {"title": "Up", "genres": "Animation Adventure Comedy Drama", "description": "An elderly widower ties thousands of balloons to his house to fulfill a lifelong dream of seeing South America."},
    {"title": "WALL-E", "genres": "Animation Adventure Family Sci-Fi", "description": "In a distant future a small waste collecting robot inadvertently embarks on a space journey that decides the fate of mankind."},
    {"title": "Coco", "genres": "Animation Adventure Comedy Family", "description": "A boy who dreams of becoming a musician enters the Land of the Dead to find his great grandfather a legendary singer."},
    {"title": "The Incredibles", "genres": "Animation Action Adventure", "description": "A family of undercover superheroes are forced into action to save the world from a vengeful fan turned villain."},
    {"title": "Django Unchained", "genres": "Drama Western", "description": "With the help of a German bounty hunter a freed slave sets out to rescue his wife from a brutal plantation owner."},
    {"title": "The Departed", "genres": "Crime Drama Thriller", "description": "An undercover cop and a mole in the police attempt to identify each other while infiltrating an Irish gang in Boston."},
    {"title": "Whiplash", "genres": "Drama Music", "description": "A promising young drummer enrolls at a cut throat music conservatory where his dreams of greatness are mentored by an abusive instructor."},
    {"title": "Mad Max: Fury Road", "genres": "Action Adventure Sci-Fi", "description": "In a post apocalyptic wasteland a woman rebels against a tyrannical ruler searching for her homeland with the help of a drifter."},
    {"title": "The Prestige", "genres": "Drama Mystery Sci-Fi Thriller", "description": "After a tragic accident two stage magicians engage in a battle to create the ultimate illusion while sacrificing everything."},
    {"title": "Memento", "genres": "Mystery Thriller", "description": "A man with short term memory loss attempts to track down his wife's murderer using notes and tattoos on his body."},
    {"title": "Se7en", "genres": "Crime Drama Mystery Thriller", "description": "Two detectives a rookie and a veteran hunt a serial killer who uses the seven deadly sins as his motives."},
    {"title": "Shutter Island", "genres": "Mystery Thriller", "description": "A US Marshal investigates the disappearance of a murderer who escaped from a hospital for the criminally insane on a remote island."},
    {"title": "Gone Girl", "genres": "Drama Mystery Thriller", "description": "With his wife's disappearance having become the focus of an intense media circus a man sees the spotlight turned on him."},
    {"title": "No Country for Old Men", "genres": "Crime Drama Thriller", "description": "Violence and mayhem ensue after a hunter stumbles upon a drug deal gone wrong and more than two million dollars in cash."},
    {"title": "Parasite", "genres": "Comedy Drama Thriller", "description": "Greed and class discrimination threaten the newly formed symbiotic relationship between the wealthy Park family and the destitute Kim clan."},
    {"title": "Joker", "genres": "Crime Drama Thriller", "description": "In Gotham City a mentally troubled comedian is disregarded by society and begins a slow descent into madness and violence."},
    {"title": "Get Out", "genres": "Horror Mystery Thriller", "description": "A young African American visits his white girlfriends parents estate where he becomes ensnared in a more sinister real reason for the invitation."},
    {"title": "A Quiet Place", "genres": "Drama Horror Sci-Fi", "description": "A family is forced to live in silence while hiding from creatures that hunt by sound in a post apocalyptic world."},
    {"title": "The Conjuring", "genres": "Horror Mystery Thriller", "description": "Paranormal investigators work to help a family terrorized by a dark presence in their farmhouse."},
    {"title": "It", "genres": "Horror", "description": "A group of bullied kids band together when a shape shifting evil clown terrorizes the town threatening their lives."},
    {"title": "Alien", "genres": "Horror Sci-Fi", "description": "The crew of a commercial spacecraft encounter a deadly life form after investigating a mysterious transmission from a desolate planet."},
    {"title": "The Exorcist", "genres": "Horror", "description": "When a young girl is possessed by a mysterious entity her mother seeks the help of two priests to save her daughter."},
    {"title": "La La Land", "genres": "Comedy Drama Music Romance", "description": "While navigating their careers in Los Angeles a pianist and an actress fall in love while attempting to reconcile their aspirations."},
    {"title": "The Notebook", "genres": "Drama Romance", "description": "A poor yet passionate young man falls in love with a rich young woman giving her a sense of freedom but they are soon separated."},
    {"title": "Eternal Sunshine of the Spotless Mind", "genres": "Drama Romance Sci-Fi", "description": "When their relationship turns sour a couple undergoes a medical procedure to have each other erased from their memories."},
    {"title": "Pride and Prejudice", "genres": "Drama Romance", "description": "A spirited young woman meets a seemingly arrogant man and gradually discovers his true generous nature beneath his proud exterior."},
    {"title": "500 Days of Summer", "genres": "Comedy Drama Romance", "description": "An offbeat romantic comedy about a woman who doesn't believe true love exists and the young man who falls for her."},
    {"title": "The Hangover", "genres": "Comedy", "description": "Three buddies wake up from a bachelor party in Las Vegas with no memory of the previous night and the bachelor missing."},
    {"title": "Superbad", "genres": "Comedy", "description": "Two co dependent high school seniors are forced to deal with separation anxiety after their plan to score alcohol for a party goes awry."},
    {"title": "Step Brothers", "genres": "Comedy", "description": "Two aimless middle aged losers still living at home are forced against their will to become roommates when their parents marry."},
    {"title": "Bridesmaids", "genres": "Comedy Romance", "description": "Competition between the maid of honor and a bridesmaid over who is the bride's best friend threatens to upend the wedding."},
    {"title": "Mean Girls", "genres": "Comedy", "description": "A teenage girl raised in Africa navigates the complex social hierarchy of a typical American high school."},
    {"title": "John Wick", "genres": "Action Crime Thriller", "description": "An ex hitman comes out of retirement to track down the gangsters that killed his dog and took everything from him."},
    {"title": "Die Hard", "genres": "Action Thriller", "description": "An off duty police officer tries to save hostages taken by terrorists during a Christmas party at a Los Angeles office building."},
    {"title": "Mission: Impossible - Fallout", "genres": "Action Adventure Thriller", "description": "Ethan Hunt and his team race against time after a mission gone wrong to prevent a global catastrophe."},
    {"title": "The Bourne Identity", "genres": "Action Mystery Thriller", "description": "A man suffering from amnesia tries to discover his true identity while being pursued by assassins."},
    {"title": "Casino Royale", "genres": "Action Adventure Thriller", "description": "Armed with a license to kill secret agent James Bond sets out on his first mission to defeat a private banker funding terrorism."},
    {"title": "Avatar", "genres": "Action Adventure Fantasy Sci-Fi", "description": "A paraplegic Marine dispatched to a moon filled with exotic life forms finds himself torn between following orders and protecting the world."},
    {"title": "Gravity", "genres": "Drama Sci-Fi Thriller", "description": "Two astronauts work together to survive after an accident leaves them stranded in space with dwindling resources."},
    {"title": "The Martian", "genres": "Adventure Drama Sci-Fi", "description": "An astronaut becomes stranded on Mars after his team assumes him dead and must find a way to signal that he is alive."},
    {"title": "Arrival", "genres": "Drama Mystery Sci-Fi", "description": "A linguist works with the military to communicate with alien life forms that have landed on Earth before tensions lead to global war."},
    {"title": "Blade Runner 2049", "genres": "Drama Mystery Sci-Fi Thriller", "description": "A young blade runner's discovery of a long buried secret leads him to track down a former blade runner who has been missing."},
    {"title": "Dune", "genres": "Action Adventure Drama Sci-Fi", "description": "A noble family becomes embroiled in a war over the galaxy's most valuable resource on a treacherous desert planet."},
    {"title": "Everything Everywhere All at Once", "genres": "Action Adventure Comedy Sci-Fi", "description": "An aging Chinese immigrant is swept up in an insane adventure where she alone can save the multiverse by exploring other universes."},
    {"title": "The Social Network", "genres": "Biography Drama", "description": "The story of how Harvard student Mark Zuckerberg created Facebook and the resulting lawsuits from former associates."},
    {"title": "The Wolf of Wall Street", "genres": "Biography Comedy Crime Drama", "description": "Based on the true story of a corrupt stockbroker who defrauded investors out of millions of dollars."},
    {"title": "Bohemian Rhapsody", "genres": "Biography Drama Music", "description": "The story of the legendary rock band Queen and lead singer Freddie Mercury leading up to their famous concert performance."},
    {"title": "A Beautiful Mind", "genres": "Biography Drama", "description": "After a brilliant but asocial mathematician accepts secret work in cryptography his life spirals into a delusional crisis."},
    {"title": "The Imitation Game", "genres": "Biography Drama Thriller War", "description": "English mathematician Alan Turing helps crack the Enigma code during World War II while struggling with his personal life."},
    {"title": "Braveheart", "genres": "Biography Drama History War", "description": "Scottish warrior William Wallace leads his countrymen in a rebellion to free his homeland from the tyranny of King Edward I."},
    {"title": "Rocky", "genres": "Drama Sport", "description": "A small time boxer gets a supremely rare chance to fight a heavyweight champion in a bout where he strives to go the distance."},
    {"title": "The Truman Show", "genres": "Comedy Drama", "description": "An insurance salesman discovers his whole life is actually a reality TV show and attempts to escape his artificial world."},
    {"title": "Groundhog Day", "genres": "Comedy Drama Fantasy Romance", "description": "A weatherman finds himself inexplicably living the same day over and over again and uses the time to transform his character."},
    {"title": "Back to the Future", "genres": "Adventure Comedy Sci-Fi", "description": "A teenager is accidentally sent back in time and must ensure his parents meet and fall in love to save his future existence."},
    {"title": "E.T. the Extra-Terrestrial", "genres": "Family Sci-Fi", "description": "A troubled child summons the courage to help a friendly alien escape Earth and return to his home world."},
    {"title": "Indiana Jones and the Raiders of the Lost Ark", "genres": "Action Adventure", "description": "An adventurous archaeologist races against time and enemies to find the legendary Ark of the Covenant before the Nazis."},
    {"title": "The Terminator", "genres": "Action Sci-Fi", "description": "A cyborg assassin is sent back from the future to kill the woman whose unborn son will lead a human resistance."},
    {"title": "Aliens", "genres": "Action Adventure Sci-Fi", "description": "The planet from the first film has been colonized but contact is lost and a rescue team headed by the lone survivor must face the terror."},
    {"title": "Predator", "genres": "Action Adventure Sci-Fi Thriller", "description": "A team of commandos on a mission in a Central American jungle finds themselves hunted by an extraterrestrial warrior."},
    {"title": "The Princess Bride", "genres": "Adventure Comedy Family Fantasy Romance", "description": "A farmhand turned pirate rescues his true love from an evil prince in a fairy tale adventure filled with action and humor."},
    {"title": "Monty Python and the Holy Grail", "genres": "Adventure Comedy Fantasy", "description": "King Arthur and his Knights of the Round Table embark on a surreal low budget quest for the Holy Grail."},
    {"title": "Zootopia", "genres": "Animation Adventure Comedy", "description": "In a city of anthropomorphic animals a bunny cop and cynical con artist fox join forces to uncover a conspiracy."},
    {"title": "Inside Out", "genres": "Animation Adventure Comedy Drama", "description": "After being uprooted from her life a young girl is guided by her emotions who struggle to cope with her new surroundings."},
    {"title": "Ratatouille", "genres": "Animation Comedy Family Fantasy", "description": "A rat who can cook makes an unusual alliance with a young kitchen worker at a famous Paris restaurant."},
    {"title": "Shrek", "genres": "Animation Adventure Comedy Fantasy", "description": "An ogre and a talkative donkey set off to rescue a princess from a dragon guarded tower for a scheming lord."},
    {"title": "Spirited Away", "genres": "Animation Adventure Family Fantasy", "description": "During her family's move a young girl wanders into a world ruled by spirits where she must work to free herself and her parents."},
    {"title": "Your Name", "genres": "Animation Drama Fantasy Romance", "description": "Two teenagers share a profound connection after they discover they are swapping bodies and must discover each other before it is too late."},
    {"title": "Howl's Moving Castle", "genres": "Animation Adventure Family Fantasy", "description": "A young woman cursed with an old body by a spiteful witch turns to a wizard and his magical moving castle for help."},
    {"title": "The Grand Budapest Hotel", "genres": "Adventure Comedy Crime Drama", "description": "A legendary concierge at a famous European hotel and his trusted lobby boy become embroiled in the theft of a priceless painting."},
    {"title": "The Big Lebowski", "genres": "Comedy Crime", "description": "A laid back slacker is drawn into a kidnapping plot after being mistaken for a millionaire who shares his name."},
    {"title": "Kill Bill: Volume 1", "genres": "Action Crime Thriller", "description": "A former assassin wakes from a coma and sets out on a blood soaked quest for revenge against her ex colleagues."},
    {"title": "Reservoir Dogs", "genres": "Crime Drama Thriller", "description": "When a simple jewelry heist goes horribly wrong the surviving criminals begin to suspect that one of them is a police informant."},
    {"title": "There Will Be Blood", "genres": "Drama", "description": "A story of family religion and oil set in the early days of business and petroleum in Southern California."},
    {"title": "12 Angry Men", "genres": "Crime Drama", "description": "A jury holdout attempts to prevent a miscarriage of justice by forcing his colleagues to reconsider the evidence in a murder trial."},
    {"title": "Taxi Driver", "genres": "Crime Drama", "description": "A mentally unstable veteran works as a nighttime taxi driver in New York City where the perceived decadence fills him with violent urges."},
]


def build_model():
    """Build and save the movie recommendation model."""
    df = pd.DataFrame(movies_data)

    # Combine genres and description for richer content features
    df["combined_features"] = df["genres"] + " " + df["description"]

    # Create TF-IDF matrix from combined features
    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(df["combined_features"])

    # Compute cosine similarity between all movies
    similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)

    # Save model artifacts
    model_artifacts = {
        "movies": df[["title", "genres", "description"]],
        "similarity_matrix": similarity_matrix,
    }

    with open("movie_recommendation_model.pkl", "wb") as f:
        pickle.dump(model_artifacts, f)

    print(f"Model built successfully with {len(df)} movies.")
    print("Saved to 'movie_recommendation_model.pkl'")
    return model_artifacts


if __name__ == "__main__":
    build_model()

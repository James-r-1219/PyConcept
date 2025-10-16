import requests
import pandas as pd
import pickle
import time
from typing import Dict, Optional, Iterator
from pathlib import Path

class OpenAlexDataFetcher:
    BASE_URL = "https://api.openalex.org"

    def __init__(self, email: Optional[str] = None):
        """
        Initializes the OpenAlex data fetcher.

        Args:
            email: Email address for API requests.
        """
        self.email = email
        self.headers = {'User-Agent': f'PyConcept/0.1 (mailto:{email})'} if email else {}
        self.concept_cache = self._load_concept_cache()

    def _load_concept_cache(self) -> Dict:
        """
        Loads the concept cache from file.

        Returns:
            A dictionary representing the concept cache.
        """
        try:
            with open('concept_cache.pkl', 'rb') as f:
                return pickle.load(f)
        except FileNotFoundError:
            # Create a new cache file
            cache = {}
            with open('concept_cache.pkl', 'wb') as f:
                pickle.dump(cache, f)
            return cache

    def _save_concept_cache(self):
        """
        Saves the concept cache to file.
        """
        with open('concept_cache.pkl', 'wb') as f:
            pickle.dump(self.concept_cache, f)

    def _search_entities(
            self,
            entity_type: str,
            filters: Optional[Dict[str, str]] = None,
            per_page: int = 200,
            cursor: Optional[str] = None,
            sort: Optional[str] = None
    ) -> Dict:
        """
        Generic entity search function supporting pagination and combined queries.

        Args:
            entity_type: Type of entity (works, authors, sources, institutions, concepts, publishers, funders).
            filters: Dictionary of filter conditions.
            per_page: Number of results per page (default 200, max 200).
            cursor: Pagination cursor (for fetching the next page).
            sort: Field to sort by.

        Returns:
            A dictionary containing results and metadata.
        """
        endpoint = f"{self.BASE_URL}/{entity_type}"
        params = {"per-page": per_page}

        if self.email:
            params["mailto"] = self.email
        if cursor:
            params["cursor"] = cursor
        if sort:
            params["sort"] = sort
        if filters:
            filter_str = ",".join(f"{k}:{v}" for k, v in filters.items())
            params["filter"] = filter_str

        try:
            response = requests.get(endpoint, params=params, headers=self.headers)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"API request error: {e}")
            return {"results": [], "meta": {}}

    def _paginated_search(
            self,
            entity_type: str,
            filters: Optional[Dict[str, str]] = None,
            per_page: int = 200,
            max_results: int = 2000,
            delay: float = 0.01,
            sort: Optional[str] = None
    ) -> Iterator[Dict]:
        """
        Safe paginated generator, strictly ensuring the number of results does not exceed max_results.

        Args:
            entity_type: Type of entity.
            filters: Dictionary of filter conditions.
            per_page: Number of results per page (API limit <= 200).
            max_results: Maximum desired number of results (strict upper limit).
            delay: Request interval (seconds).
            sort: Field to sort by.

        Returns:
            A generator for entity data.
        """
        # Calculate optimal request strategy
        if max_results <= per_page:
            data = self._search_entities(
                entity_type,
                filters,
                per_page=max_results,
                cursor="*",
                sort=sort
            )
            yield from data.get("results", [])[:max_results]
            print(f"Fetched {max_results} records.")
            return

        # Pagination process
        cursor = "*"
        count = 0
        buffer = []  # Temporary storage for results

        while count < max_results:
            current_per_page = min(per_page, max_results - count)

            data = self._search_entities(
                entity_type,
                filters,
                per_page=current_per_page,
                cursor=cursor,
                sort=sort
            )

            results = data.get("results", [])
            if not results:
                break

            buffer.extend(results)
            count += len(results)
            print(f"Fetched {count} records.")

            if "next_cursor" in data.get("meta", {}):
                cursor = data["meta"]["next_cursor"]
                time.sleep(delay)
            else:
                break

        # Final quantity check (to prevent overflow on the last page)
        yield from buffer[:max_results]

    def _search_works(
            self,
            title: Optional[str] = None,
            abstract: Optional[str] = None,
            fulltext: Optional[str] = None,
            author: Optional[str] = None,
            institution: Optional[str] = None,
            source_id: Optional[str] = None,
            year: Optional[str] = None,
            from_publication_date: Optional[str] = None,
            to_publication_date: Optional[str] = None,
            doi: Optional[str] = None,
            topics_id: Optional[str] = None,
            concepts_id: Optional[str] = None,
            is_oa: Optional[bool] = None,
            type_crossref: Optional[str] = None,
            max_results: int = 2000,
            **kwargs
    ) -> Iterator[Dict]:
        """
        Searches for academic works.

        Args:
            title: Title search.
            abstract: Abstract search.
            fulltext: Fulltext search.
            author: Author search.
            institution: Institution search.
            source_id: Source ID.
            year: Publication year.
            from_publication_date: Start publication date.
            to_publication_date: End publication date.
            doi: DOI.
            topics_id: Topic ID.
            concepts_id: Concept ID.
            is_oa: Whether it is open access.
            type_crossref: Work type.
            max_results: Maximum number of results.

        Returns:
            A generator for work data.
        """
        filters = {}
        # Direct search
        if title: filters["title.search"] = title
        if abstract: filters["abstract.search"] = abstract
        if fulltext: filters["fulltext.search"] = fulltext

        # Indirect search
        if author: filters["author.display_name.search"] = author
        if institution: filters["institutions.display_name.search"] = institution

        # Simple filter
        if source_id: filters["primary_location.source.id"] = source_id
        if year: filters["publication_year"] = year
        if from_publication_date: filters["from_publication_date"] = from_publication_date
        if to_publication_date: filters["to_publication_date"] = to_publication_date
        if doi: filters["doi"] = doi
        if topics_id: filters["topics.id"] = topics_id
        if concepts_id: filters["concepts.id"] = concepts_id
        if is_oa: filters["is_oa"] = is_oa
        if type_crossref: filters["type_crossref"] = type_crossref

        return self._paginated_search(
            "works",
            filters=filters,
            max_results=max_results,
            sort="publication_date:desc",
            **kwargs
        )

    def _search_concepts(
            self,
            concept_id: Optional[str] = None,
            concept_name: Optional[str] = None,
            description: Optional[str] = None,
            level: Optional[int] = None,
            works_count: Optional[str] = None,
            max_results: int = 2000,
            **kwargs
    ) -> Iterator[Dict]:
        """
        Searches for academic concepts.

        Args:
            concept_id: Concept ID.
            concept_name: Concept name.
            description: Concept description.
            level: Concept level.
            works_count: Number of related works.
            max_results: Maximum number of results.

        Returns:
            A generator for concept data.
        """
        filters = {}
        if concept_name: filters["display_name.search"] = concept_name
        if description: filters["description.search"] = description
        if concept_id: filters["ids.openalex"] = concept_id
        if level: filters["level"] = level
        if works_count: filters["works_count"] = works_count

        return self._paginated_search(
            "concepts",
            filters=filters,
            max_results=max_results,
            **kwargs
        )


    def _get_concept_details(self, concept_id: str) -> dict:
        """
        Retrieves detailed information about a concept, including its ancestors (with caching).

        Args:
            concept_id: Concept ID.

        Returns:
            A dictionary of concept details.
        """
        # Check cache
        if concept_id in self.concept_cache:
            return self.concept_cache[concept_id]

        # Actual API call
        concept_generator = self._search_concepts(concept_id=concept_id, max_results=1)
        concept_data = next(concept_generator)

        # Extract key information and cache
        cache_entry = {
            "id": concept_data["id"],
            "name": concept_data["display_name"],
            "level": concept_data["level"],
            "ancestors": [
                {
                    "id": a["id"],
                    "name": a["display_name"],
                    "level": a["level"]
                }
                for a in concept_data.get("ancestors", [])
            ]
        }

        self.concept_cache[concept_id] = cache_entry
        self._save_concept_cache()

        return cache_entry

    def fetch_data(
            self,
            concept_id: str,
            from_publication_date: str,
            to_publication_date: str,
            max_records: int = 100
    ) -> pd.DataFrame:
        """
        Fetches data for a specified concept within a given date range.

        Args:
            concept_id: Concept ID.
            from_publication_date: Start date (YYYY-MM-DD).
            to_publication_date: End date (YYYY-MM-DD).
            max_records: Maximum number of records.

        Returns:
            A processed DataFrame of the fetched data.
        """
        papers = list(self._search_works(
            concepts_id=concept_id,
            from_publication_date=from_publication_date,
            to_publication_date=to_publication_date,
            max_results=max_records
        ))

        # Store processed data
        processed_data = []

        for paper in papers:
            paper_id = paper["id"]
            paper_concept_ids = {c["id"] for c in paper.get("concepts", [])}
            paper_info = {
                "id": paper_id,
                "doi": paper.get("doi", ""),
                "date": paper["publication_date"],
                "title": paper["title"],
                "cited_by": paper["cited_by_count"],
                "is_oa": paper.get("is_oa", False),
                "type": paper.get("type", ""),
                "concepts": [],  # Stores L3+ concepts and their L1 ancestors
                "l1_disciplines": set()  # Stores all L1 disciplines
            }

            # Process each concept
            for concept in paper.get("concepts", []):
                # Only process L3 and above concepts
                if concept.get("level", 0) < 3:
                    continue

                concept_id = concept["id"]

                # Get concept details (with caching)
                concept_details = self._get_concept_details(concept_id)

                # Extract L1 ancestors
                l1_ancestors = []
                for ancestor in concept_details.get("ancestors", []):
                    if ancestor.get("level") == 1 and ancestor["id"] in paper_concept_ids:
                        l1_ancestors.append({
                            "id": ancestor["id"],
                            "name": ancestor["name"]
                        })
                        # Add to the paper's L1 discipline set
                        paper_info["l1_disciplines"].add(ancestor["id"])

                # Add to concept list
                paper_info["concepts"].append({
                    "id": concept_id,
                    "name": concept_details["name"],
                    "level": concept_details["level"],
                    "l1_ancestors": l1_ancestors
                })

            # Convert L1 discipline set to a list
            paper_info["l1_disciplines"] = list(paper_info["l1_disciplines"])
            processed_data.append(paper_info)

        return pd.DataFrame(processed_data)

    def update_concept_cache(self, max_results: int = 100000):
        """
        Updates the concept cache.

        Args:
            max_results: Maximum number of concepts to fetch.
        """
        concept_generator = self._search_concepts(max_results=max_results)

        for concept_data in concept_generator:
            if concept_data["level"] >= 3 and concept_data["id"] not in self.concept_cache:
                concept_id = concept_data["id"]
                # Extract key information and cache
                cache_entry = {
                    "id": concept_data["id"],
                    "name": concept_data["display_name"],
                    "level": concept_data["level"],
                    "ancestors": [
                        {
                            "id": a["id"],
                            "name": a["display_name"],
                            "level": a["level"]
                        }
                        for a in concept_data.get("ancestors", [])
                    ]
                }

                self.concept_cache[concept_id] = cache_entry

        # Save the updated cache
        self._save_concept_cache()
        return self.concept_cache

    def save_data(self, data: pd.DataFrame, output_dir: Path, filename: str = "research_data.pkl"):
        """
        Saves the fetched research data.

        Args:
            data: Research data DataFrame.
            output_dir: Output directory.
            filename: Filename.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        file_path = output_dir / filename
        data.to_pickle(file_path)
        print(f"Research data saved to {file_path}")
        return file_path

    @staticmethod
    def load_data(input_dir: Path, filename: str = "research_data.pkl") -> pd.DataFrame:
        """
        Loads saved research data.

        Args:
            input_dir: Input directory.
            filename: Filename.

        Returns:
            Loaded research data DataFrame.
        """
        file_path = input_dir / filename
        data = pd.read_pickle(file_path)
        print(f"Loaded {len(data)} records from {file_path}")
        return data

    def describe_data(self, data: pd.DataFrame) -> str:
        """
        Provides a brief description of the fetched research data.

        Args:
            data: Research data DataFrame.

        Returns:
            A string describing the data.
        """
        if data.empty:
            return "Data is empty."

        description = f"""
        Data Overview:
        - Total Records: {len(data)}
        - Time Range: {data['date'].min()} to {data['date'].max()}
        - Number of Concepts Involved: {sum(len(concepts) for concepts in data['concepts'])}
        """
        # - Open Access Ratio: {data['is_oa'].mean() * 100:.1f}%
        # - Average Citations: {data['cited_by'].mean():.1f}

        # Add document type distribution
        if 'type' in data.columns:
            type_counts = data['type'].value_counts()
            description += "\n    Document Type Distribution:"
            for type_name, count in type_counts.items():
                description += f"\n        - {type_name}: {count} articles ({count / len(data) * 100:.2f}%)"

        return description
